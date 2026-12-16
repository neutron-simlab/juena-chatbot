"""Thinking levels: what each means, who gets them, and the real neutron graph."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args
from unittest.mock import AsyncMock

import pytest
from langchain_core.runnables import RunnableLambda

import app.composer as composer
from juena.agents.levels import (
    NEUTRON_LEVELS, PHYSICS_ONLY, SINGLE_SOURCE, SPECIALIST_LEVELS, NeutronAnswerMiddleware,
)
from juena.agents.specialists.neutron_research import agent as neutron_agent
from juena.agents.specialists.neutron_research import tools as neutron_tools
from juena.agents.specialists.software import agent as software_agent
from juena_core.agents.specialist_runtime import SPECIALIST_TOOL_CALL_LIMIT
from juena_core.agents.thinking_level import LEVEL_BUDGET_REFUSAL
from juena_core.schema.server import ThinkingLevel
from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext


def test_the_composer_core_and_the_specialists_name_the_same_levels() -> None:
    assert set(SPECIALIST_LEVELS) == set(get_args(ThinkingLevel)) == set(composer.THINKING_LEVELS)
    assert composer.DEFAULT_LEVEL == "balanced"


def test_balanced_is_bounded_and_deep_keeps_todays_ceiling() -> None:
    assert SPECIALIST_LEVELS["balanced"].tool_budget == 40
    assert SPECIALIST_LEVELS["deep"].tool_budget == SPECIALIST_TOOL_CALL_LIMIT
    # The report is forced REPORT_RESERVE calls before the ceiling; the
    # strategy tells the specialist the number it can plan with.
    assert "about 30 research tool calls" in SPECIALIST_LEVELS["balanced"].strategy
    assert "about 140 research tool calls" in SPECIALIST_LEVELS["deep"].strategy


def _captured_levels(monkeypatch, module, build) -> Any:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(module, "build_chat_model", lambda **kwargs: object())
    monkeypatch.setattr(module, "build_specialist_backend", lambda **kwargs: object())
    monkeypatch.setattr(
        module, "build_specialist_middleware",
        lambda **kwargs: captured.update(kwargs) or [object()],
    )
    monkeypatch.setattr(module, "create_agent", lambda **kwargs: RunnableLambda(lambda state: state))
    build()
    return captured["levels"]


@pytest.mark.parametrize("unattended", [False, True])
def test_only_interactive_specialists_apply_levels(monkeypatch, unattended) -> None:
    """Background research keeps its own 400-call budget."""
    expected = None if unattended else SPECIALIST_LEVELS
    monkeypatch.setattr(software_agent, "sandbox_enabled", lambda: False)
    monkeypatch.setattr(software_agent, "build_tools", lambda *_args, **_kwargs: [])

    software = _captured_levels(monkeypatch, software_agent, lambda: software_agent.build_software_specialist(
        repo_manager=SimpleNamespace(cache_dir=Path("/tmp/repos")), vector_index=object(),
        has_repo_research=True, context7_tools=[], summarizer_model=object(), fallback_models=[],
        unattended=unattended,
    ))
    neutron = _captured_levels(monkeypatch, neutron_agent, lambda: neutron_agent.build_neutron_research_specialist(
        tavily_tool=None, summarizer_model=object(), fallback_models=[], unattended=unattended,
    ))

    assert software is expected
    assert neutron is (None if unattended else NEUTRON_LEVELS)


@pytest.mark.asyncio
@pytest.mark.parametrize(("level", "searches", "extracts", "listings_run"), [
    ("balanced", 3, 2, 35), ("deep", 10, 5, 40), (None, 20, 6, 40),
])
async def test_one_neutron_batch_meets_the_web_limits_and_the_level_budget(
    monkeypatch, level, searches, extracts, listings_run,
) -> None:
    """Refused web calls do not spend the total budget. Every ID gets one answer."""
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

    batch = [
        {"name": name, "args": {argument: f"{prefix}{i}"}, "id": f"{name}-{i}"}
        for name, argument, prefix, count in [
            ("tavily_search", "query", "", 21),
            ("tavily_extract", "url", "", 7),
            ("ls", "path", "/inputs/n", 40),
        ]
        for i in range(count)
    ]
    model = ToolModel(responses=[
        AIMessage(content="", tool_calls=batch),
        AIMessage(content="", tool_calls=[{
            "name": "SpecialistReport", "id": "report",
            "args": {"status": "completed", "finding": "Research result", "limitations": ["Bounded search"]},
        }]),
    ])
    monkeypatch.setattr(neutron_agent, "build_chat_model", lambda **kwargs: model)
    monkeypatch.setattr(neutron_tools, "tavily_extract", tavily_extract)
    monkeypatch.setattr(personal_tools, "personal_key", AsyncMock(return_value="fake-key"))
    agent = neutron_agent.build_neutron_research_specialist(
        tavily_tool=tavily_search, summarizer_model=model, fallback_models=[],
    )["runnable"]
    context = RuntimeModelContext(provider="blablador", model="fake", user_id="user-a", level=level)

    result = await agent.ainvoke({"messages": [("user", "Research the question.")]}, context=context)

    assert executed == {"tavily_search": searches, "tavily_extract": extracts}
    answers = Counter(m.tool_call_id for m in result["messages"] if isinstance(m, ToolMessage))
    assert all(answers[call["id"]] == 1 for call in batch)
    refused = [m.tool_call_id for m in result["messages"] if isinstance(m, ToolMessage) and m.content == LEVEL_BUDGET_REFUSAL]
    assert refused == [f"ls-{i}" for i in range(listings_run, 40)]
    assert "Finding: Research result" in result["messages"][-1].content
    assert result["messages"][-1].additional_kwargs["juena_outcome_verified"] is True


def _composer_tools_app() -> None:
    import streamlit as st

    import app.composer as composer

    st.session_state.setdefault("selected_provider", "blablador")
    composer.render_composer_tools(disabled=st.session_state.get("running", False))


def test_the_composer_offers_one_level_and_a_model_and_starts_balanced() -> None:
    from streamlit.testing.v1 import AppTest

    from juena_core.llms_providers import get_available_models, get_default_model

    page = AppTest.from_function(_composer_tools_app).run()
    [levels] = page.get("button_group")
    [model] = page.selectbox
    assert page.session_state.selected_level == "balanced"
    assert levels.value == "balanced"
    assert model.options == [composer.format_model_name("blablador", m) for m in get_available_models("blablador")]
    assert page.session_state.selected_model == get_default_model("blablador")

    levels.set_value("deep").run()
    assert page.session_state.selected_level == "deep"

    # A stale or unknown value on a fresh page falls back to the default
    # instead of sending no level.
    fresh = AppTest.from_function(_composer_tools_app)
    fresh.session_state.selected_level = "quick"
    fresh.run()
    assert fresh.session_state.selected_level == "balanced"


def test_the_composer_tools_are_disabled_while_a_response_runs() -> None:
    """A message sent during a response guides it; the response keeps the
    level and model it started with."""
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_function(_composer_tools_app)
    page.session_state.running = True
    page.run()

    assert page.get("button_group")[0].disabled
    assert page.selectbox[0].disabled


@pytest.mark.asyncio
@pytest.mark.parametrize(("level", "physics_only"), [("balanced", False), ("deep", False), ("deep", True)])
async def test_neutron_stops_rephrased_queries_and_still_reports(monkeypatch, level, physics_only):
    from langchain.tools import tool
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage

    from juena.agents import personal_tools

    calls = []
    offered = []

    @tool
    async def tavily_search(query: str) -> dict:
        """Return the same evidence with different search metadata."""
        calls.append(query)
        return {"query": query, "results": [{"url": "https://example.org", "content": "Same", "score": len(calls)}]}

    class ToolModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            offered.append({t["function"]["name"] if isinstance(t, dict) else t.name for t in tools})
            return self

    model = ToolModel(responses=[
        *(AIMessage(content="", tool_calls=[
            {"name": "tavily_search", "args": {"query": str(i)}, "id": f"query-{i}"},
        ]) for i in range(4)),
        AIMessage(content="", tool_calls=[{
            "name": "SpecialistReport", "id": "report",
            "args": {"status": "completed", "finding": "Limited evidence"},
        }]),
    ])
    monkeypatch.setattr(neutron_agent, "build_chat_model", lambda **kwargs: model)
    monkeypatch.setattr(personal_tools, "personal_key", AsyncMock(return_value="fake-key"))
    graph = neutron_agent.build_neutron_research_specialist(
        tavily_tool=tavily_search, summarizer_model=model, fallback_models=[],
    )["runnable"]
    context = RuntimeModelContext(provider="blablador", model="fake", user_id="user-a", level=level)
    objective = f"{PHYSICS_ONLY} Explain contrast." if physics_only else "Find the missing fact."
    result = await graph.ainvoke({"messages": [("user", objective)]}, context=context)
    if physics_only:
        assert not calls
        assert offered[0] == {"ask_user", "SpecialistReport"}
    else:
        assert calls == ["0", "1", "2"]
        assert {"tavily_search", "tavily_extract"} <= offered[2]
        assert not {"tavily_search", "tavily_extract"} & offered[3]
        assert "read_file" in offered[3]
        assert offered[4] == {"SpecialistReport"}
    assert "Finding: Limited evidence" in result["messages"][-1].content


@pytest.mark.asyncio
async def test_search_ceiling_keeps_targeted_verification_and_fresh_evidence_resets_stalls():
    from langchain.agents.middleware import ModelRequest
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    from juena.agents.specialists.neutron_research.web import NeutronWebMiddleware

    middleware = NeutronWebMiddleware()
    runtime = SimpleNamespace(context={"level": "deep"})
    state = {"messages": [HumanMessage(content=f"{SINGLE_SOURCE} Verify a table.")]}
    state.update(middleware.before_agent(state, runtime))
    assert state["web_remaining"] == {"tavily_search": 3, "tavily_extract": 2}
    state["web_remaining"]["tavily_search"] = 0
    tools = [SimpleNamespace(name=name) for name in ("tavily_search", "tavily_extract", "read_file")]
    request = ModelRequest(model=None, messages=state["messages"], system_message=SystemMessage(content="Research"),
                           tools=tools, runtime=runtime, state=state)
    handler = AsyncMock()
    await middleware.awrap_model_call(request, handler)
    assert [t.name for t in handler.call_args.args[0].tools] == ["tavily_extract", "read_file"]

    for i, (content, stalled) in enumerate([
        ("Extraction failed", 1),
        ("Source: https://example.org\n\nTable with units", 0),
        ("Source: https://example.org\nTable  with units", 1),
    ]):
        state["messages"].extend([
            AIMessage(content=""),
            ToolMessage(tool_call_id=str(i), name="tavily_extract", content=content),
        ])
        state.update(middleware.before_model(state, runtime))
        assert state["web_stalled"] == stalled


@pytest.mark.asyncio
async def test_supervisor_uses_recorded_turn_level_for_neutron_scope():
    from langchain.agents.middleware import ModelRequest
    from langchain_core.messages import SystemMessage

    middleware = NeutronAnswerMiddleware()
    for level, phrase in [("balanced", "direct result"), ("deep", "competing"), (None, None)]:
        request = ModelRequest(model=None, messages=[], system_message=SystemMessage(content="Delegate."),
                               state={"turn_level": level})
        handler = AsyncMock()
        await middleware.awrap_model_call(request, handler)
        prompt = handler.call_args.args[0].system_message.text
        if phrase:
            assert PHYSICS_ONLY in prompt and phrase in prompt
            assert "requested citations" in prompt
        else:
            assert prompt == "Delegate."


def test_web_limit_still_applies_when_the_model_batches_a_report_with_a_search():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from juena.agents.specialists.neutron_research.web import NeutronWebMiddleware

    middleware = NeutronWebMiddleware()
    runtime = SimpleNamespace(context={"level": "balanced"})
    state = {"messages": [HumanMessage(content=f"{PHYSICS_ONLY} Explain diffraction.")]}
    state.update(middleware.before_agent(state, runtime))
    state["messages"].extend([
        AIMessage(content="", tool_calls=[
            {"name": "tavily_search", "args": {"query": "diffraction"}, "id": "search"},
            {"name": "SpecialistReport", "args": {}, "id": "report"},
        ]),
        ToolMessage(tool_call_id="report", name="SpecialistReport", content="Reported."),
    ])
    update = middleware.after_model(state, runtime)
    assert [message.tool_call_id for message in update["messages"]] == ["search"]
