"""Tests for specialist-owned models, tools, backends, and skills."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from deepagents.backends import CompositeBackend, StateBackend
from deepagents.middleware.skills import SkillsMiddleware
from langchain.agents.middleware import TodoListMiddleware
from langchain_core.runnables import RunnableLambda

from juena_core.agents.specialist_outcome import REPORT_REMINDER_KEY
from juena_core.agents import specialist_runtime
from juena_core.agents.loop_guard import RepeatedToolCallMiddleware
from juena_core.agents.specialist_outcome import SpecialistOutcomeMiddleware
from juena.agents.specialists.neutron_research import agent as neutron_agent
from juena.agents.specialists.neutron_research import tools as neutron_tools
from juena.agents.specialists.software import agent as software_agent
from juena.agents.specialists.software import tools as software_tools
from juena_core.schema.llm_models import BlabladorModelName
from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext


def test_software_tool_assembly_owns_repository_and_context7(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository_tools = [object(), object()]
    context7_tools = [object(), object()]
    repo_manager = object()
    vector_index = object()
    calls: list[tuple[object, object]] = []

    monkeypatch.setattr(
        software_tools,
        "build_code_chat_tools",
        lambda manager, index: calls.append((manager, index)) or repository_tools,
    )

    assert software_tools.build_tools(
        repo_manager,
        vector_index,
        has_repo_research=True,
        context7_tools=context7_tools,
    ) == [*repository_tools, *context7_tools]
    assert calls == [(repo_manager, vector_index)]

    calls.clear()
    assert software_tools.build_tools(
        repo_manager,
        vector_index,
        has_repo_research=False,
        context7_tools=context7_tools,
    ) == context7_tools
    assert calls == []


def test_neutron_tool_assembly_adds_tavily_only_when_available() -> None:
    tavily = object()

    assert neutron_tools.build_tools(tavily) == [tavily, neutron_tools.tavily_extract]
    assert neutron_tools.build_tools(None) == []


@pytest.mark.parametrize("can_execute", [False, True])
def test_software_specialist_owns_fixed_model_and_runtime(
    monkeypatch: pytest.MonkeyPatch,
    can_execute: bool,
) -> None:
    created: dict[str, Any] = {}
    model = object()
    backend = object()
    tools = [
        SimpleNamespace(name="search_code_semantic"),
        SimpleNamespace(name="resolve-library-id"),
    ]
    middleware = [object()]
    runnable = RunnableLambda(lambda state: state)
    repo_manager = SimpleNamespace(cache_dir=Path("/tmp/repos"))
    vector_index = object()

    built_models: list[dict[str, Any]] = []
    monkeypatch.setattr(
        software_agent,
        "build_chat_model",
        lambda **kwargs: built_models.append(kwargs) or model,
    )
    monkeypatch.setattr(
        software_agent,
        "build_specialist_backend",
        lambda **kwargs: created.__setitem__("backend_kwargs", kwargs) or backend,
    )
    monkeypatch.setattr(software_agent, "sandbox_enabled", lambda: can_execute)
    monkeypatch.setattr(
        software_agent, "build_sandbox_backend",
        lambda **kwargs: created.__setitem__("backend_kwargs", kwargs) or backend,
    )
    monkeypatch.setattr(software_agent, "build_tools", lambda *_args, **_kwargs: tools)
    monkeypatch.setattr(
        software_agent,
        "build_specialist_middleware",
        lambda **kwargs: created.__setitem__("middleware_kwargs", kwargs) or middleware,
    )
    monkeypatch.setattr(
        software_agent,
        "create_agent",
        lambda **kwargs: created.__setitem__("agent_kwargs", kwargs) or runnable,
    )

    spec = software_agent.build_software_specialist(
        repo_manager=repo_manager,
        vector_index=vector_index,
        has_repo_research=True,
        context7_tools=[object()],
        summarizer_model=object(),
        fallback_models=[],
    )

    model_settings = {
        "provider": software_agent.SOFTWARE_SPECIALIST_PROVIDER,
        "temperature": 0.0,
        "max_tokens": 32_768,
        "streaming": True,
        "max_retries": 0,
    }
    # The primary first, then its backup with the same settings.
    assert built_models == [
        {**model_settings, "model": software_agent.SOFTWARE_SPECIALIST_MODEL},
        {**model_settings, "model": software_agent.SOFTWARE_SPECIALIST_BACKUP_MODEL},
        {"provider": software_agent.SOFTWARE_SPECIALIST_PROVIDER, "model": "alias-fast",
         "max_tokens": 1024, "max_retries": 0},
    ]
    assert created["backend_kwargs"]["repo_cache_root"] == repo_manager.cache_dir
    assert created["agent_kwargs"]["model"] is model
    assert created["agent_kwargs"]["tools"][:len(tools)] == list(tools)
    extra_names = [tool.name for tool in created["agent_kwargs"]["tools"][len(tools):]]
    expected = ["ask_user", "research_repository", "verify_call"]
    if can_execute:
        expected.extend(["analyze_tiff", "inspect_data", "plot_data", "fit_data"])
    assert extra_names == expected
    assert ("fit_data" in created["agent_kwargs"]["system_prompt"]) is can_execute
    wired = created["agent_kwargs"]["middleware"]
    assert type(wired[0]).__name__ == "PersonalToolsMiddleware"
    # With the sandbox, the step that keeps executed scripts comes before the sandbox middleware.
    assert [m.name for m in wired[1:-len(middleware)]] == (["KeepScripts"] if can_execute else [])
    assert wired[-len(middleware):] == middleware
    assert created["agent_kwargs"]["response_format"].schema.__name__ == "SpecialistReport"
    assert "protected_tool_names" not in created["middleware_kwargs"]
    assert created["agent_kwargs"]["context_schema"] is RuntimeModelContext
    assert spec["name"] == software_agent.SOFTWARE_SPECIALIST_NAME
    assert spec["description"] == software_agent.SOFTWARE_SPECIALIST_DESCRIPTION
    assert "Python or shell execution" in spec["description"]
    assert created["middleware_kwargs"]["interrupt_on"] == ({"execute": False} if can_execute else None)
    assert bool(created["middleware_kwargs"]["execution_middleware"]) is can_execute
    assert spec["runnable"] is runnable


def test_software_specialist_runs_on_hzdr_with_juwels_backup() -> None:
    assert (
        software_agent.SOFTWARE_SPECIALIST_MODEL
        == BlabladorModelName.DEEPSEEK_V41_FLASH_HZDR.value
    )
    assert (
        software_agent.SOFTWARE_SPECIALIST_BACKUP_MODEL
        == BlabladorModelName.DEEPSEEK_V41_FLASH_JUWELS.value
    )


def test_neutron_research_specialist_runs_on_hzdr_with_juwels_backup() -> None:
    assert (
        neutron_agent.NEUTRON_RESEARCH_SPECIALIST_MODEL
        == BlabladorModelName.DEEPSEEK_V41_FLASH_HZDR.value
    )
    assert (
        neutron_agent.NEUTRON_RESEARCH_SPECIALIST_BACKUP_MODEL
        == BlabladorModelName.DEEPSEEK_V41_FLASH_JUWELS.value
    )


@pytest.mark.asyncio
async def test_foreground_commands_run_automatically_but_clarification_pauses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from deepagents.backends.protocol import ExecuteResponse
    from deepagents.backends.sandbox import BaseSandbox
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage, ToolMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from juena_core.artifacts import ArtifactStore, set_artifact_store_for_tests
    from juena_core.sandbox.evidence import record_sandbox_execution

    executed: list[str] = []

    class Sandbox(BaseSandbox):
        id = "test-sandbox"

        def execute(self, command, *, timeout=None):
            executed.append(command)
            record_sandbox_execution(command=command, status="completed", exit_code=0)
            return ExecuteResponse(output="2\n", exit_code=0, truncated=False)

        def upload_files(self, files):
            raise AssertionError("No upload expected")

        def download_files(self, paths):
            raise AssertionError("No download expected")

    class ToolModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    commands = ["python -c 'print(1 + 1)'", "python -c 'print(4 / 2)'"]
    model = ToolModel(responses=[
        *[AIMessage(content="", tool_calls=[{
            "name": "execute", "args": {"command": command}, "id": f"execute-{i}",
        }]) for i, command in enumerate(commands)],
        AIMessage(content="", tool_calls=[{
            "name": "ask_user", "id": "question",
            "args": {"question": "Which units should I use?", "options": ["meV", "eV"]},
        }]),
        AIMessage(content="", tool_calls=[{
            "name": "SpecialistReport", "id": "report",
            "args": {"status": "completed", "finding": "Both calculations return 2; use meV."},
        }]),
    ])
    monkeypatch.setattr(software_agent, "build_chat_model", lambda **kwargs: model)
    monkeypatch.setattr(software_agent, "sandbox_enabled", lambda: True)
    monkeypatch.setattr(software_agent, "build_sandbox_backend", lambda **kwargs: Sandbox())
    monkeypatch.setattr(software_agent, "build_tools", lambda *args, **kwargs: [])
    monkeypatch.setattr(software_agent, "_SPECIALIST_SKILLS_PATH", tmp_path / "no-skills")
    store = ArtifactStore(tmp_path / "artifacts", tmp_path / "audit.jsonl")
    set_artifact_store_for_tests(store)
    try:
        agent = software_agent.build_software_specialist(
            repo_manager=None, vector_index=None, has_repo_research=False,
            context7_tools=[], summarizer_model=model, fallback_models=[],
            checkpointer=InMemorySaver(),
        )["runnable"]
        config = {"configurable": {"thread_id": "automatic"}}
        context = RuntimeModelContext(
            provider="blablador", model="fake", user_id="user-a",
            thread_id="automatic", run_id="run-1",
        )
        result = await agent.ainvoke(
            {"messages": [("user", "Calculate both expressions, then ask for my units.")]},
            config, context=context,
        )
        assert executed == commands
        [question] = result["__interrupt__"]
        assert question.value["kind"] == "clarification"
        snapshot = await agent.aget_state(config)
        assert [event["exit_code"] for event in snapshot.values["execution_events"]] == [0, 0]
        records = store.claim_for_message("user-a", "automatic")
        assert len(records) == 4  # A command and an output for each execution.
        assert all(record["category"] == "record" for record in records)

        result = await agent.ainvoke(Command(resume={question.id: "meV"}), config, context=context)
        assert "__interrupt__" not in result
        assert executed == commands  # Resuming does not repeat either command.
        assert any(isinstance(message, ToolMessage) and message.content == "meV"
                   for message in result["messages"])
        assert "Status: completed" in result["messages"][-1].content
        assert "Executions: 2 -- completed (exit 0), completed (exit 0)." in result["messages"][-1].content
        # Tool calls and a clarification pause never trigger the report reminder.
        assert not any(
            message.additional_kwargs.get(REPORT_REMINDER_KEY) for message in result["messages"]
        )
    finally:
        set_artifact_store_for_tests(None)


def test_neutron_specialist_owns_fixed_model_and_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: dict[str, Any] = {}
    model = object()
    backend = CompositeBackend(StateBackend(), {})
    tavily = object()
    tools = [tavily]
    middleware = [object()]
    runnable = RunnableLambda(lambda state: state)

    built_models: list[dict[str, Any]] = []
    monkeypatch.setattr(
        neutron_agent,
        "build_chat_model",
        lambda **kwargs: built_models.append(kwargs) or model,
    )
    monkeypatch.setattr(
        neutron_agent,
        "build_specialist_backend",
        lambda **kwargs: created.__setitem__("backend_kwargs", kwargs) or backend,
    )
    monkeypatch.setattr(neutron_agent, "build_tools", lambda _tool: tools)
    monkeypatch.setattr(
        neutron_agent,
        "build_specialist_middleware",
        lambda **kwargs: created.__setitem__("middleware_kwargs", kwargs) or middleware,
    )
    monkeypatch.setattr(
        neutron_agent,
        "create_agent",
        lambda **kwargs: created.__setitem__("agent_kwargs", kwargs) or runnable,
    )

    spec = neutron_agent.build_neutron_research_specialist(
        tavily_tool=tavily,
        summarizer_model=object(),
        fallback_models=[],
    )

    model_settings = {
        "provider": neutron_agent.NEUTRON_RESEARCH_SPECIALIST_PROVIDER,
        "temperature": 0.6,
        "max_tokens": 32_768,
        "streaming": True,
        "max_retries": 0,
    }
    # The primary first, then its backup with the same settings.
    assert built_models == [
        {**model_settings, "model": neutron_agent.NEUTRON_RESEARCH_SPECIALIST_MODEL},
        {**model_settings, "model": neutron_agent.NEUTRON_RESEARCH_SPECIALIST_BACKUP_MODEL},
    ]
    assert "repo_cache_root" not in created["backend_kwargs"]
    assert created["agent_kwargs"]["model"] is model
    assert created["agent_kwargs"]["tools"][:-1] == list(tools)
    assert created["agent_kwargs"]["tools"][-1].name == "ask_user"
    assert created["agent_kwargs"]["middleware"][2:-2] == middleware
    assert type(created["agent_kwargs"]["middleware"][0]).__name__ == "PersonalToolsMiddleware"
    assert created["agent_kwargs"]["middleware"][0].tool_names == {"tavily_search", "tavily_extract"}
    assert created["agent_kwargs"]["response_format"].schema.__name__ == "SpecialistReport"
    assert created["agent_kwargs"]["context_schema"] is RuntimeModelContext
    assert spec["name"] == neutron_agent.NEUTRON_RESEARCH_SPECIALIST_NAME
    assert spec["description"] == neutron_agent.NEUTRON_RESEARCH_SPECIALIST_DESCRIPTION
    assert spec["runnable"] is runnable


@pytest.mark.asyncio
@pytest.mark.parametrize("unattended", [False, True])
async def test_neutron_web_budgets_allow_reporting_and_leave_background_budget_unchanged(
    monkeypatch, unattended,
) -> None:
    from collections import Counter
    from unittest.mock import AsyncMock

    from langchain.tools import tool
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage, ToolMessage

    from juena.agents import personal_tools

    executed = Counter()

    @tool
    async def tavily_search(query: str) -> str:
        """Return a search excerpt."""
        executed["tavily_search"] += 1
        return query

    @tool
    async def tavily_extract(url: str) -> str:
        """Return a selected page."""
        executed["tavily_extract"] += 1
        return url

    class ToolModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    model = ToolModel(responses=[
        AIMessage(content="", tool_calls=[
            {"name": name, "args": {argument: str(i)}, "id": f"{name}-{i}"}
            for name, argument, count in [("tavily_search", "query", 21), ("tavily_extract", "url", 7)]
            for i in range(count)
        ]),
        AIMessage(content="", tool_calls=[{
            "name": "SpecialistReport", "id": "report",
            "args": {"status": "completed", "finding": "Research result", "limitations": ["Bounded search"]},
        }]),
    ])
    monkeypatch.setattr(neutron_agent, "build_chat_model", lambda **kwargs: model)
    monkeypatch.setattr(neutron_tools, "tavily_extract", tavily_extract)
    monkeypatch.setattr(personal_tools, "personal_key", AsyncMock(return_value="fake-key"))
    agent = neutron_agent.build_neutron_research_specialist(
        tavily_tool=tavily_search, summarizer_model=model, fallback_models=[], unattended=unattended,
    )["runnable"]
    context = RuntimeModelContext(provider="blablador", model="fake", user_id="user-a")
    # A fresh invocation receives a fresh budget, even on the same compiled graph.
    for _ in range(2):
        executed.clear()
        result = await agent.ainvoke({"messages": [("user", "Research the question.")]}, context=context)
        assert executed == {"tavily_search": 21 if unattended else 20, "tavily_extract": 7 if unattended else 6}
        blocked = [m for m in result["messages"] if isinstance(m, ToolMessage) and m.status == "error"]
        assert {m.name for m in blocked} == (set() if unattended else {"tavily_search", "tavily_extract"})
        assert "Finding: Research result" in result["messages"][-1].content
        assert result["messages"][-1].additional_kwargs["juena_outcome_verified"] is True


def _write_skill(skills_dir: Path, name: str = "plot-report") -> Path:
    skill_dir = skills_dir / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        f"name: {name}\n"
        "description: Produce a specialist-owned artifact report.\n"
        "---\n\n"
        "# Plot report\n",
        encoding="utf-8",
    )
    return skill_dir


def test_skills_middleware_requires_a_valid_owned_skill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_skills = tmp_path / "empty"
    empty_skills.mkdir()
    invalid_skill = empty_skills / "invalid"
    invalid_skill.mkdir()
    (invalid_skill / "SKILL.md").write_text("# Missing frontmatter\n", encoding="utf-8")
    empty_body_skill = empty_skills / "empty-body"
    empty_body_skill.mkdir()
    (empty_body_skill / "SKILL.md").write_text(
        "---\nname: empty-body\ndescription: Has no authored instructions.\n---\n",
        encoding="utf-8",
    )
    owned_skills = tmp_path / "software-skills"
    _write_skill(owned_skills)

    monkeypatch.setattr(
        specialist_runtime,
        "create_summarization_middleware",
        lambda *_args: object(),
    )

    assert specialist_runtime.has_authored_skills(None) is False
    assert specialist_runtime.has_authored_skills(empty_skills) is False
    assert specialist_runtime.has_authored_skills(owned_skills) is True

    no_skills_backend = specialist_runtime.build_specialist_backend(skills_dir=empty_skills)
    owner_backend = specialist_runtime.build_specialist_backend(skills_dir=owned_skills)
    assert "/skills/" not in no_skills_backend.routes
    assert "/skills/" in owner_backend.routes

    no_skills_middleware = specialist_runtime.build_specialist_middleware(
        backend=no_skills_backend,
        summarizer_model=object(),
        fallback_models=[],
        filesystem_tool_descriptions={},
        skills_dir=empty_skills,
        skills_label="No skills",
        specialist_name="test-specialist",
    )
    owner_middleware = specialist_runtime.build_specialist_middleware(
        backend=owner_backend,
        summarizer_model=object(),
        fallback_models=[],
        filesystem_tool_descriptions={},
        skills_dir=owned_skills,
        skills_label="Software",
        specialist_name="test-specialist",
    )

    assert not any(isinstance(item, SkillsMiddleware) for item in no_skills_middleware)
    assert sum(isinstance(item, SkillsMiddleware) for item in owner_middleware) == 1
    assert sum(
        isinstance(item, SpecialistOutcomeMiddleware) for item in owner_middleware
    ) == 1
    assert not any(
        isinstance(item, TodoListMiddleware)
        for middleware in (no_skills_middleware, owner_middleware)
        for item in middleware
    )
    assert all(
        sum(isinstance(item, RepeatedToolCallMiddleware) for item in middleware) == 1
        for middleware in (no_skills_middleware, owner_middleware)
    )


def test_packaged_jscatter_skill_is_lazily_discoverable() -> None:
    skills_dir = software_agent._SPECIALIST_SKILLS_PATH
    backend = specialist_runtime.build_specialist_backend(skills_dir=skills_dir)
    middleware = SkillsMiddleware(
        backend=backend,
        sources=[("/skills/", "Software")],
    )

    update = middleware.before_agent({}, object(), {})

    assert update is not None
    metadata = update["skills_metadata"]
    jscatter = next(item for item in metadata if item["name"] == "jscatter")
    assert "neutron and X-ray scattering" in jscatter["description"]
    assert jscatter["path"] == "/skills/jscatter/SKILL.md"

    rendered = middleware._format_skills_list(metadata)
    assert "**jscatter**" in rendered
    assert "Read `/skills/jscatter/SKILL.md` for full instructions" in rendered
