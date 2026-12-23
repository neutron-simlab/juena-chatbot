"""Assemble the JueNA supervisor and its explicitly registered specialists."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langgraph.graph.state import CompiledStateGraph

from juena_core.agents.ask_user import build_ask_user_tool
from juena_core.agents.backends import build_supervisor_backend
from juena_core.agents.specialist_outcome import ArtifactMessageMiddleware
from juena.research.delivery import ResearchDeliveryMiddleware
from juena_core.agents.specialist_runtime import (
    build_fallback_models,
    build_supervisor_middleware,
    load_markdown,
)
from juena.agents.levels import NeutronAnswerMiddleware
from juena.agents.specialists.neutron_research import (
    NEUTRON_RESEARCH_SPECIALIST_NAME,
    build_neutron_research_specialist,
)
from juena.agents.specialists.software import SOFTWARE_SPECIALIST_NAME, build_software_specialist
from juena.agents.unchecked import UncheckedAnswerMiddleware
from juena_core.llms_providers import build_chat_model
from juena_core.log import get_logger
from juena.indexing.bootstrap import survey_repositories
from juena.indexing.repo_manager import RepoManager
from juena.indexing.rag_index import build_search_index
from juena_core.schema.llm_models import BlabladorModelName, Provider
from juena_core.server.agent.registry import register_agent_factory
from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext
from juena_core.server.database.checkpointer import get_checkpointer
from juena_core.server.database.store import get_store
from juena.tools.context7 import Context7Runtime, load_optional_context7_tools
from juena.tools.research import build_research_tools
from juena.tools.tavily import load_optional_tavily_tool

logger = get_logger(__name__)

JUENA_AGENT_ID = "juena"
SUMMARIZER_PROVIDER = Provider.BLABLADOR.value
SUMMARIZER_MODEL = BlabladorModelName.GPT_OSS.value
# The supervisor usually runs on the default model, DeepSeek at HZDR, so the
# default alone is no backup. JUWELS serves the same model under its own limit.
SUPERVISOR_BACKUP_MODEL = BlabladorModelName.DEEPSEEK_V41_FLASH_JUWELS.value
SUPERVISOR_TASK_DESCRIPTION = """Delegate a substantive domain task to a specialist.
Give the specialist a self-contained objective with only the relevant user context and
saved preferences. Prefer one specialist; use more only for an explicit comparison or
clearly independent aspects that need different expertise. Resolve an ambiguous request
with ask_user before delegating rather than guessing on the user's behalf.
Keep all software research and data analysis for one objective in a single software task.

Every result arrives as a `<specialist_report>` block paired with a
`<verified_by_server>` block. The second block is written by the server from the actual
sandbox exit codes and the artifact store; it overrides anything the report claims.

Available specialist types:
{available_agents}
"""


class OneSoftwareTask(AgentMiddleware):
    """Keep simultaneous software requests under one planner. Leave later turns alone."""

    async def awrap_model_call(self, request, handler):
        # Merge before the model update announces tool IDs in the activity stream.
        response = await handler(request)
        message = response.result[-1]
        calls = getattr(message, "tool_calls", [])
        software = [
            c
            for c in calls
            if c["name"] == "task" and c["args"].get("subagent_type") == SOFTWARE_SPECIALIST_NAME
        ]
        if len(software) < 2 or any(not isinstance(c["args"].get("description"), str) for c in software):
            return response
        first = software[0]
        parts = dict.fromkeys(c["args"]["description"] for c in software)
        objective = "Plan all the following parts together in one report.\n\n" + "\n\n".join(parts)
        combined = {**first, "args": {**first["args"], "description": objective}}
        merged = [combined if c is first else c for c in calls if c is first or c not in software]
        extra = {k: v for k, v in message.additional_kwargs.items() if k != "tool_calls"}
        updated = message.model_copy(update={"tool_calls": merged, "additional_kwargs": extra})
        return replace(response, result=[*response.result[:-1], updated])


@dataclass
class JuenaAgentResources:
    """Keep long-lived resources alive for the cached supervisor graph.

    Attributes:
        app: The compiled supervisor graph.
        context7_runtime: The Context7 tools the graph was built with.
        background_specialists: Builders for unattended specialists, by name.
    """

    app: CompiledStateGraph
    context7_runtime: Context7Runtime | None = None
    #: Builders for unattended specialists. Each job supplies its own persistent
    #: checkpointer; no idle second set of compiled graphs is retained.
    background_specialists: dict[str, Any] = field(default_factory=dict)


async def create_juena_agent(
    provider: str,
    model: str,
) -> tuple[JuenaAgentResources, CompiledStateGraph]:
    """Build the strict supervisor and both first-class specialists.

    Args:
        provider: Model provider for the supervisor.
        model: Model name for the supervisor.

    Returns:
        The resources to keep alive, and the compiled supervisor graph.
    """

    repo_manager = RepoManager()
    vector_index = build_search_index()
    survey = survey_repositories(repo_manager, vector_index)
    bootstrap_problems = survey.problems
    # The graph is cached for the life of the process. Keep the catalogue and
    # search tools when repositories are configured, even before first ingest
    # or while clones are missing. Their live results report current availability
    # and recover after ingestion/bootstrap without rebuilding the agent.
    has_repo_research = bool(repo_manager.repo_ids)
    if bootstrap_problems:
        logger.warning(
            "Repository research is degraded (%d repository(s) usable): %s. "
            "A missing clone is fixed by `python -m juena.indexing.bootstrap`; "
            "a missing index is the ingestion job's business.",
            len(survey.searchable),
            "; ".join(bootstrap_problems),
        )

    supervisor_model = build_chat_model(provider=provider, model=model)
    summarizer_model = build_chat_model(
        provider=SUMMARIZER_PROVIDER,
        model=SUMMARIZER_MODEL,
        temperature=0.0,
    )
    # Compaction thresholds follow the summarizer's context profile. Specialists
    # need a matching window instead of the smaller GPT-OSS context limit.
    specialist_summarizer_model = build_chat_model(
        provider=Provider.BLABLADOR.value,
        model=BlabladorModelName.QWEN38_FLASH_NEXT_JUWELS.value,
        temperature=0.0,
        max_tokens=32_768,
    )
    context7_runtime = await load_optional_context7_tools()
    context7_tools = (
        tuple(context7_runtime.tools) if context7_runtime is not None else ()
    )
    tavily_tool = load_optional_tavily_tool()
    fallback_models = build_fallback_models()

    specialist_builders = [
        partial(
            build_software_specialist,
            repo_manager=repo_manager,
            vector_index=vector_index,
            has_repo_research=has_repo_research,
            context7_tools=context7_tools,
            summarizer_model=specialist_summarizer_model,
            fallback_models=fallback_models,
        ),
        partial(
            build_neutron_research_specialist,
            tavily_tool=tavily_tool,
            summarizer_model=specialist_summarizer_model,
            fallback_models=fallback_models,
        ),
    ]

    specialists = [build() for build in specialist_builders]
    background_specialists = {
        spec["name"]: partial(build, unattended=True)
        for spec, build in zip(specialists, specialist_builders, strict=True)
    }

    store = get_store()
    supervisor_backend = build_supervisor_backend(store)
    # Core owns the middleware stack and its order (order is nesting order).
    # `extra` is the one place to add to it, between PatchToolCallsMiddleware
    # and RuntimeModelMiddleware.
    middleware = build_supervisor_middleware(
        backend=supervisor_backend,
        summarizer_model=summarizer_model,
        fallback_models=[
            *build_fallback_models([(Provider.BLABLADOR.value, SUPERVISOR_BACKUP_MODEL)]),
            *fallback_models,
        ],
        # Raw specialists: `build_supervisor_middleware` applies the delegation
        # boundary itself. See `juena_core.agents.delegation` for what may cross
        # into a specialist and what comes back.
        subagents=specialists,
        # SUPERVISOR.md owns delegation policy; the task tool carries the
        # specialist names and descriptions. Passed explicitly because core's
        # default says "execution evidence" where this one says "sandbox exit
        # codes".
        task_description=SUPERVISOR_TASK_DESCRIPTION,
        extra=(
            ArtifactMessageMiddleware(),
            OneSoftwareTask(),
            NeutronAnswerMiddleware(NEUTRON_RESEARCH_SPECIALIST_NAME),
            UncheckedAnswerMiddleware(),
            # Declares the private, checkpointed marker `check_research` stamps
            # when it delivers a background result, so a crash on either side
            # of the checkpoint cannot make collection deliver it twice or lose it.
            ResearchDeliveryMiddleware(),
        ),
    )

    agent = create_agent(
        model=supervisor_model,
        tools=[
            build_ask_user_tool(JUENA_AGENT_ID),
            *build_research_tools(list(background_specialists)),
        ],
        system_prompt=load_markdown("juena.agents", "SUPERVISOR.md"),
        middleware=middleware,
        context_schema=RuntimeModelContext,
        checkpointer=get_checkpointer(),
        store=store,
        name=JUENA_AGENT_ID,
    ).with_config({"recursion_limit": 1000})

    resources = JuenaAgentResources(
        app=agent,
        context7_runtime=context7_runtime,
        background_specialists=background_specialists,
    )
    return (resources, agent)


register_agent_factory(JUENA_AGENT_ID, create_juena_agent, set_as_default=True)
