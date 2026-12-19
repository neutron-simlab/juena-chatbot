"""Build the first-class software specialist."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from deepagents.middleware.subagents import CompiledSubAgent
from langchain.agents import create_agent
from juena.agents.personal_tools import PersonalToolsMiddleware
from langchain.agents.structured_output import ToolStrategy
from langgraph.checkpoint.base import BaseCheckpointSaver

from juena_core.agents.ask_user import build_ask_user_tool
from juena_core.config import settings
from juena.agents.levels import SPECIALIST_LEVELS
from juena_core.agents.specialist_runtime import (
    UNATTENDED_NOTICE,
    build_specialist_backend,
    build_specialist_middleware,
    has_authored_skills,
    load_markdown,
)
from juena.agents.specialists.software.kept_scripts import keep_scripts
from juena.agents.specialists.software.tools import (
    FILESYSTEM_TOOL_DESCRIPTIONS,
    build_tools,
)
from juena_core.llms_providers import build_chat_model, same_model
from juena_core.schema.agents import SpecialistReport
from juena_core.schema.llm_models import BlabladorModelName, Provider
from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext
from juena_core.sandbox.middleware import SandboxExecutionMiddleware
from juena_core.sandbox.runtime import build_sandbox_backend, sandbox_enabled
from juena.sandbox.software import repository_software_prompt
from juena.tools.detector import analyze_tiff
from juena.tools.sans import fit_data, inspect_data, plot_data
from juena.tools.source_research import build_source_tools

SOFTWARE_SPECIALIST_NAME = "software-specialist"
SOFTWARE_SPECIALIST_DESCRIPTION = (
    "Investigate research software, staged code or errors, indexed JueNA "
    "repositories, and upstream library documentation. Use this specialist for "
    "code reading, repository behavior, configuration, debugging, and software guidance. "
    "**It owns every question about JueNA's indexed repositories** -- which ones exist, "
    "what each is for, what is searchable -- including when the question also names "
    "neutron science, because it holds the only tools that can answer it. "
    "Delegate Python or shell execution, calculations, data fitting, plots, and generated files here; "
    "inspect uploaded detector TIFFs with the TIFF skill, including previews, histograms, "
    "region statistics, and frame comparisons; "
    "when the sandbox is enabled, this specialist can execute them automatically in isolation."
)
SOFTWARE_SPECIALIST_PROVIDER = Provider.BLABLADOR.value
# HZDR is much faster per call but limited to about 30 requests a minute, so
# juena_core paces it; JUWELS serves the same model when HZDR still refuses.
SOFTWARE_SPECIALIST_MODEL = BlabladorModelName.DEEPSEEK_V41_FLASH_HZDR.value
SOFTWARE_SPECIALIST_BACKUP_MODEL = BlabladorModelName.DEEPSEEK_V41_FLASH_JUWELS.value
_SPECIALIST_SKILLS_PATH = Path(__file__).with_name("skills")


def build_software_prompt(
    *, has_repo_research: bool, has_context7: bool | None, unattended: bool = False
) -> str:
    """Append truthful runtime capability status to the authored prompt.

    Args:
        has_repo_research: Whether the repository catalogue and search tools
            are present.
        has_context7: Whether Context7 is available; None leaves its status
            out, for when it is decided per user at run time.
        unattended: Whether this prompt is for the background-research copy,
            which cannot execute code.

    Returns:
        The system prompt.
    """

    prompt = load_markdown("juena.agents.specialists.software", "AGENT.md")
    repo_status = (
        "Repository catalogue and search tools are available. Use the live catalogue "
        "to check what is indexed; an empty catalogue means ingestion is still needed. "
        "Read-only `/repos` access is available for repositories cloned on disk."
        if has_repo_research
        else (
            "The local repository index is unavailable. Do not claim to inspect local "
            "repositories or invent repository paths, code, or line numbers."
        )
    )
    context7_status = (
        "Context7 documentation tools are available for upstream libraries and frameworks."
        if has_context7
        else (
            "Context7 is unavailable. Do not claim to have checked upstream documentation; "
            "state when an answer requires external verification."
        )
    )
    if has_repo_research and not unattended:
        repo_status += (
            "\n- To locate a Python, C, C++ or Fortran declaration or signature, start with "
            "`research_repository` alone. Keep the full question in `query`. If known, give "
            "the exact name separately in `symbol`, preferably qualified like `Job.step`. "
            "For a name shared by several files, include the model or file in `query`."
            "\n- For direct calls between Python files use `verify_call` with the exact "
            "`caller` and describe the operation in `query`. A caller may use several functions."
            "\n- Group independent lookups together. Both tools check the indexed commit "
            "and search by meaning when needed. Never pair a lookup with a second search "
            "for the same fact. If the result matches, cite its name, path and line number "
            "and finish without reopening the file. Include all parameters when quoting a "
            "multiline signature. Read more only if evidence is missing, such as a parameter "
            "cut off in the excerpt or the implementation behind a declaration."
        )
    can_execute = sandbox_enabled() and not unattended
    execution_status = (
        "Sandboxed Python and shell execution is available. Write generated plots as PNG "
        "files under `/workspace/outputs`. Save reusable scripts and requested result files "
        "there too; the application collects, displays, and attaches them automatically. "
        f"{repository_software_prompt()} "
        "After a successful command reports collected artifacts, do not inspect, encode, "
        "or print those files. Never attempt package installation or network access. "
        f"One command may run for at most {settings().EXECUTE_TIMEOUT_SECONDS} seconds; "
        "the `execute` tool rejects a larger `timeout`."
        if can_execute
        else "Sandboxed execution is unavailable. Do not claim to run Python or generate plots."
    )
    capabilities = (
        f"{prompt}\n## Runtime capabilities\n\n"
        f"- {repo_status}\n"
        + (f"- {context7_status}\n" if has_context7 is not None else "")
        + f"- {execution_status}\n"
    )
    if can_execute:
        capabilities += "\n" + load_markdown("juena.agents.specialists.software", "FITTING.md")
    if not unattended:
        return capabilities
    return f"{capabilities}\n## Running unattended\n\n{UNATTENDED_NOTICE}\n"


def build_software_specialist(
    *,
    repo_manager: Any,
    vector_index: Any,
    has_repo_research: bool,
    context7_tools: Sequence[Any],
    summarizer_model: Any,
    fallback_models: list[Any],
    unattended: bool = False,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledSubAgent:
    """Compile the software specialist with its own model, tools, and backend.

    ``unattended`` compiles the copy that background research runs: no
    ``ask_user`` and no sandbox, because a job nobody is watching cannot answer
    an interrupt. Foreground commands run automatically, with execution evidence
    still recorded by the sandbox middleware.

    Args:
        repo_manager: The configured repository clones.
        vector_index: The juena-rag search client.
        has_repo_research: Whether to add the repository tools and ``/repos``.
        context7_tools: The Context7 tools; empty when not configured.
        summarizer_model: Model that summarizes a history that grows too long.
        fallback_models: Models to try when the main one fails.
        unattended: Build the background-research copy.
        checkpointer: Where the run saves its progress; background jobs pass
            their own.

    Returns:
        The specialist's name, description and compiled graph.
    """

    repo_cache_root = repo_manager.cache_dir if has_repo_research else None
    can_execute = sandbox_enabled() and not unattended
    backend = (
        build_sandbox_backend(
            repo_cache_root=repo_cache_root,
            skills_dir=_SPECIALIST_SKILLS_PATH,
            has_skills=has_authored_skills(_SPECIALIST_SKILLS_PATH),
        )
        if can_execute
        else build_specialist_backend(
            repo_cache_root=repo_cache_root,
            workspace_writable=not unattended,
            skills_dir=_SPECIALIST_SKILLS_PATH,
        )
    )
    # Streaming and max_retries=0: see MODEL_MAX_RETRIES in juena_core.agents.specialist_runtime.
    model_settings = {
        "provider": SOFTWARE_SPECIALIST_PROVIDER,
        "temperature": 0.0,
        "max_tokens": 32_768,
        "streaming": True,
        "max_retries": 0,
    }
    model = build_chat_model(model=SOFTWARE_SPECIALIST_MODEL, **model_settings)
    backup = build_chat_model(model=SOFTWARE_SPECIALIST_BACKUP_MODEL, **model_settings)
    specialist_tools = list(
        build_tools(
            repo_manager,
            vector_index,
            has_repo_research=has_repo_research,
            context7_tools=context7_tools,
        )
    )
    if not unattended:
        specialist_tools.append(build_ask_user_tool(SOFTWARE_SPECIALIST_NAME))
        if has_repo_research:
            selector = build_chat_model(
                provider=SOFTWARE_SPECIALIST_PROVIDER, model="alias-fast", max_tokens=1024, max_retries=0
            )
            specialist_tools.extend(build_source_tools(repo_manager, vector_index, selector))
    if can_execute:
        specialist_tools.extend([analyze_tiff, inspect_data, plot_data, fit_data])
    middleware = build_specialist_middleware(
        backend=backend,
        summarizer_model=summarizer_model,
        # A fallback that calls the same model would fail the same way.
        fallback_models=[m for m in (backup, *fallback_models) if not same_model(m, model)],
        filesystem_tool_descriptions=FILESYSTEM_TOOL_DESCRIPTIONS,
        skills_dir=_SPECIALIST_SKILLS_PATH,
        skills_label="Software",
        specialist_name=SOFTWARE_SPECIALIST_NAME,
        # Keep execution evidence and an explicit automatic policy together.
        # Unattended jobs receive neither execution nor questions.
        execution_middleware=(SandboxExecutionMiddleware(),) if can_execute else (),
        interrupt_on={"execute": False} if can_execute else None,
        unattended=unattended,
        # Background jobs keep their own budget; levels are per message.
        levels=None if unattended else SPECIALIST_LEVELS,
    )
    if can_execute:
        # First, so it sees whether a command succeeded; the sandbox deletes scripts after the answer.
        middleware = [keep_scripts(backend), *middleware]
    if context7_tools:
        middleware = [PersonalToolsMiddleware("context7", ("resolve-library-id", "query-docs")), *middleware]
    runnable = create_agent(
        model=model,
        tools=specialist_tools,
        system_prompt=build_software_prompt(
            has_repo_research=has_repo_research,
            has_context7=None if context7_tools else False,
            unattended=unattended,
        ),
        middleware=middleware,
        response_format=ToolStrategy(SpecialistReport),
        context_schema=RuntimeModelContext,
        checkpointer=checkpointer,
        name="juena_software_specialist",
    )
    return {
        "name": SOFTWARE_SPECIALIST_NAME,
        "description": SOFTWARE_SPECIALIST_DESCRIPTION,
        "runnable": runnable,
    }
