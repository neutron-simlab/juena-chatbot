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
from juena.agents.levels import SPECIALIST_LEVELS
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
    assert neutron is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("level", "listings_run"), [("balanced", 14), ("deep", 20), (None, 20)])
async def test_one_neutron_batch_meets_the_web_limits_and_the_level_budget(monkeypatch, level, listings_run) -> None:
    """21 searches, 7 extracts and 20 listings in one batch. The web limits
    refuse one search and one extract at every level. Balanced then grants
    the remaining slots of its 40 in order and refuses the last six listings.
    Every call gets exactly one answer, and the run still reports."""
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
            ("ls", "path", "/inputs/n", 20),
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

    assert executed == {"tavily_search": 20, "tavily_extract": 6}
    answers = Counter(m.tool_call_id for m in result["messages"] if isinstance(m, ToolMessage))
    assert all(answers[call["id"]] == 1 for call in batch)
    refused = [m.tool_call_id for m in result["messages"] if isinstance(m, ToolMessage) and m.content == LEVEL_BUDGET_REFUSAL]
    assert refused == [f"ls-{i}" for i in range(listings_run, 20)]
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
