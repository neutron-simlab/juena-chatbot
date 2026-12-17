"""Thinking levels: what each means, who gets them, and the real neutron graph."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args
from unittest.mock import AsyncMock

import pytest
from deepagents.backends import CompositeBackend, StateBackend
from langchain_core.runnables import RunnableLambda

import app.composer as composer
from juena.agents.levels import (
    FOLLOW_UP, NEUTRON_LEVELS, PHYSICS_ONLY, SINGLE_SOURCE, SPECIALIST_LEVELS, NeutronAnswerMiddleware,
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
    monkeypatch.setattr(module, "build_specialist_backend", lambda **kwargs: CompositeBackend(StateBackend(), {}))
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


def _scripted_neutron(monkeypatch, batches, *, page="Table with units", checkpointer=None):
    """Build the real neutron graph with a scripted model and fake web tools.

    Returns the graph, the web calls that ran, and the tools offered on each model turn.
    """
    from langchain.tools import tool
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage

    from juena.agents import personal_tools

    ran, offered = [], []

    @tool
    async def tavily_search(query: str) -> dict:
        """Return the same evidence for every query."""
        ran.append(query)
        return {"query": query, "results": [{"url": "https://example.org", "content": "Same"}]}

    @tool
    async def tavily_extract(url: str, query: str | None = None) -> str:
        """Return a page."""
        ran.append(url)
        return f"Source: {url}\n\n{page}"

    class ToolModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            offered.append({t["function"]["name"] if isinstance(t, dict) else t.name for t in tools})
            return self

    report = ("SpecialistReport", {"status": "completed", "finding": "Limited evidence"})
    model = ToolModel(responses=[
        AIMessage(content="", tool_calls=[
            {"name": name, "args": args, "id": f"{turn}-{i}"} for i, (name, args) in enumerate(batch)
        ])
        for turn, batch in enumerate([*batches, [report]])
    ])
    monkeypatch.setattr(neutron_agent, "build_chat_model", lambda **kwargs: model)
    monkeypatch.setattr(neutron_tools, "tavily_extract", tavily_extract)
    monkeypatch.setattr(personal_tools, "personal_key", AsyncMock(return_value="fake-key"))
    graph = neutron_agent.build_neutron_research_specialist(
        tavily_tool=tavily_search, summarizer_model=model, fallback_models=[], checkpointer=checkpointer,
    )["runnable"]
    return graph, ran, offered


def _neutron_context(level):
    return RuntimeModelContext(provider="blablador", model="fake", user_id="user-a", level=level)


@pytest.mark.asyncio
@pytest.mark.parametrize(("level", "prefix", "searches"), [
    ("balanced", "", 3), ("deep", "", 4), ("deep", SINGLE_SOURCE, 3), ("deep", FOLLOW_UP, 3),
    ("balanced", PHYSICS_ONLY, 1), ("deep", PHYSICS_ONLY, 1),
])
async def test_each_kind_of_neutron_question_gets_its_own_searches(monkeypatch, level, prefix, searches):
    """A physics question can still check one fact; it never loses the web completely."""
    graph, ran, offered = _scripted_neutron(
        monkeypatch, [[("tavily_search", {"query": str(i)})] for i in range(4)],
    )

    result = await graph.ainvoke({"messages": [("user", f"{prefix} What is it?")]}, context=_neutron_context(level))

    assert ran == [str(i) for i in range(searches)]
    assert all("tavily_search" in tools for tools in offered[:searches])
    assert ("tavily_search" in offered[4]) is (searches == 4)
    # The page read has its own allowance, so a found source can still be opened.
    assert "tavily_extract" in offered[4]
    if prefix == PHYSICS_ONLY:
        assert offered[0] == {
            "ask_user", "read_file", "write_file", "tavily_search", "tavily_extract", "SpecialistReport",
        }
    assert "Finding: Limited evidence" in result["messages"][-1].content


@pytest.mark.asyncio
async def test_a_spent_web_allowance_leaves_three_local_steps_and_then_notes_and_report(monkeypatch):
    """Enough to search a saved page, read it and write it up, but no endless listing."""
    web = [*(("tavily_search", {"query": str(i)}) for i in range(3)),
           *(("tavily_extract", {"url": f"https://{i}.org"}) for i in range(2))]
    graph, ran, offered = _scripted_neutron(monkeypatch, [
        web,
        [("grep", {"pattern": "units", "path": "/"})],
        [("read_file", {"file_path": "/large_tool_results/page"})],
        [("write_file", {"file_path": "/findings/table.md", "content": "Units"})],
    ])

    await graph.ainvoke({"messages": [("user", "Find it.")]}, context=_neutron_context("balanced"))

    assert len(ran) == 5
    assert offered[1:] == [{"grep", "read_file", "write_file", "edit_file", "SpecialistReport"}] * 3 + [
        {"write_file", "SpecialistReport"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("left", "says"), [
    ({"tavily_search": 3, "tavily_extract": 2}, None),
    ({"tavily_search": 0, "tavily_extract": 2}, "0 web searches and 2 page reads"),
    ({"tavily_search": 0, "tavily_extract": 0}, "no tool can search again"),
])
async def test_the_model_reads_last_how_much_web_is_left(left, says):
    """In the system prompt it overlooked this and kept planning another search."""
    from langchain.agents.middleware import ModelRequest
    from langchain_core.messages import HumanMessage, SystemMessage

    from juena.agents.specialists.neutron_research.web import NeutronWebMiddleware

    messages = [HumanMessage(content="Find it.")]
    request = ModelRequest(model=None, messages=messages, system_message=SystemMessage(content="Research"), tools=[],
                           state={"messages": messages, "web_scope": "", "web_remaining": left, "local_rounds": 0})
    handler = AsyncMock()
    await NeutronWebMiddleware().awrap_model_call(request, handler)

    sent = handler.call_args.args[0]
    assert sent.system_message.text == "Research"
    assert sent.messages[0] is messages[0]
    if says:
        assert says in sent.messages[-1].text
    else:
        assert sent.messages == messages


@pytest.mark.asyncio
async def test_long_pages_do_not_end_web_research(monkeypatch):
    """Pages this long are saved to a file and replaced by a notice in the chat."""
    page = "\n".join(f"row {i} of the table" for i in range(6000))
    graph, ran, offered = _scripted_neutron(monkeypatch, [
        [("tavily_extract", {"url": "https://a.org"})],
        [("tavily_extract", {"url": "https://b.org"})],
        [("tavily_search", {"query": "next"})],
    ], page=page)

    result = await graph.ainvoke({"messages": [("user", "Read both.")]}, context=_neutron_context("deep"))

    pages = [m for m in result["messages"] if m.type == "tool" and m.name == "tavily_extract"]
    assert all("Tool result too large" in m.text for m in pages)
    assert {"tavily_search", "tavily_extract"} <= offered[2]
    assert ran[-1] == "next"


@pytest.mark.asyncio
async def test_a_question_asked_before_the_web_limits_existed_can_be_answered(monkeypatch):
    from langchain.agents.middleware import AgentMiddleware
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    saver, config = InMemorySaver(), {"configurable": {"thread_id": "paused"}}
    with monkeypatch.context() as before_update:
        before_update.setattr(neutron_agent, "NeutronWebMiddleware", AgentMiddleware)
        graph, _, _ = _scripted_neutron(
            before_update, [[("ask_user", {"question": "Which?", "options": ["a", "b"]})]], checkpointer=saver,
        )
        paused = await graph.ainvoke({"messages": [("user", "Find it.")]}, config, context=_neutron_context("balanced"))
    assert paused["__interrupt__"]

    graph, ran, _ = _scripted_neutron(monkeypatch, [[("tavily_search", {"query": "after"})]], checkpointer=saver)
    result = await graph.ainvoke(Command(resume="a"), config, context=_neutron_context("balanced"))

    assert ran == ["after"]
    assert "Finding: Limited evidence" in result["messages"][-1].content


@pytest.mark.asyncio
@pytest.mark.parametrize(("level", "specialists", "steered", "length_rule"), [
    ("balanced", [], False, None),
    ("balanced", ["neutron-research-specialist"], False, "aim for 120 words"),
    ("deep", ["neutron-research-specialist"], False, "aim for 180 words"),
    ("balanced", ["neutron-research-specialist"], True, "aim for 120 words"),
    ("balanced", ["software-specialist"], False, None),
    ("balanced", ["software-specialist", "neutron-research-specialist"], False, None),
])
async def test_only_neutron_answers_get_the_length_rule(level, specialists, steered, length_rule):
    from langchain.agents.middleware import ModelRequest
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    def delegation(name):
        return AIMessage(content="", tool_calls=[{
            "name": "task", "id": name, "args": {"description": "Question", "subagent_type": name},
        }])

    # An earlier turn's neutron answer says nothing about this one.
    messages = [HumanMessage(content="Earlier"), delegation("neutron-research-specialist"), HumanMessage(content="Now"),
                *(delegation(name) for name in specialists)]
    if steered:
        messages.append(HumanMessage(content="In nm, please", additional_kwargs={"steering": {}}))
    request = ModelRequest(model=None, messages=messages, system_message=SystemMessage(content="Delegate."),
                           state={"turn_level": level, "messages": messages})
    handler = AsyncMock()
    await NeutronAnswerMiddleware(neutron_agent.NEUTRON_RESEARCH_SPECIALIST_NAME).awrap_model_call(request, handler)
    prompt = handler.call_args.args[0].system_message.text

    assert PHYSICS_ONLY in prompt and "requested citations" in prompt
    if length_rule:
        assert length_rule in prompt
    else:
        assert "words" not in prompt and "final neutron answer" not in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(("level", "objectives", "sent"), [
    ("deep", ["First", "Second"], ["First", f"{FOLLOW_UP} Second"]),
    # These already carry an allowance no larger than a follow-up's.
    ("deep", ["First", f"{PHYSICS_ONLY} Second"], ["First", f"{PHYSICS_ONLY} Second"]),
    (None, ["First", "Second"], ["First", "Second"]),
])
@pytest.mark.parametrize("parallel", [False, True])
async def test_only_a_repeated_neutron_delegation_in_one_turn_is_a_follow_up(level, objectives, sent, parallel):
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.prebuilt.tool_node import ToolCallRequest

    neutron = neutron_agent.NEUTRON_RESEARCH_SPECIALIST_NAME

    def delegation(objective, name=neutron):
        return {"name": "task", "id": objective, "type": "tool_call",
                "args": {"description": objective, "subagent_type": name}}

    software = delegation("Code", "software-specialist")
    calls = [delegation(objective) for objective in objectives]
    batches = [[software, *calls]] if parallel else [[software], *([call] for call in calls)]
    messages = [HumanMessage(content="Earlier"), AIMessage(content="", tool_calls=[delegation("Old")]),
                HumanMessage(content="Now"), *(AIMessage(content="", tool_calls=batch) for batch in batches)]
    middleware = NeutronAnswerMiddleware(neutron)
    received = []
    for call in [software, *calls]:
        handler = AsyncMock()
        await middleware.awrap_tool_call(ToolCallRequest(
            tool_call=call, tool=None, runtime=None, state={"turn_level": level, "messages": messages},
        ), handler)
        received.append(handler.call_args.args[0].tool_call["args"]["description"])

    assert received == ["Code", *sent]


@pytest.mark.asyncio
async def test_a_turn_without_a_level_leaves_the_supervisor_prompt_alone():
    from langchain.agents.middleware import ModelRequest
    from langchain_core.messages import SystemMessage

    request = ModelRequest(model=None, messages=[], system_message=SystemMessage(content="Delegate."),
                           state={"turn_level": None, "messages": []})
    handler = AsyncMock()
    await NeutronAnswerMiddleware(neutron_agent.NEUTRON_RESEARCH_SPECIALIST_NAME).awrap_model_call(request, handler)
    assert handler.call_args.args[0] is request


def test_web_limit_still_applies_when_the_model_batches_a_report_with_a_search():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from juena.agents.specialists.neutron_research.web import NeutronWebMiddleware

    middleware = NeutronWebMiddleware()
    runtime = SimpleNamespace(context={"level": "balanced"})
    state = {"messages": [HumanMessage(content=f"{PHYSICS_ONLY} Explain diffraction.")]}
    state.update(middleware.before_agent(state, runtime))
    state["messages"].extend([
        AIMessage(content="", tool_calls=[
            {"name": "tavily_search", "args": {"query": "diffraction"}, "id": "search-1"},
            {"name": "tavily_search", "args": {"query": "diffraction again"}, "id": "search-2"},
            {"name": "SpecialistReport", "args": {}, "id": "report"},
        ]),
        ToolMessage(tool_call_id="report", name="SpecialistReport", content="Reported."),
    ])
    update = middleware.after_model(state, runtime)
    assert [message.tool_call_id for message in update["messages"]] == ["search-2"]
