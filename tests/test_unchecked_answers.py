"""Answers without a source are marked, live and when the chat is opened again."""

from __future__ import annotations

from uuid import uuid4

import pytest
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from juena.agents.unchecked import NO_SOURCE, UNCHECKED_KEY, NoSourceMiddleware, UncheckedAnswerMiddleware
from juena.tools.tavily import tavily_search as real_search
from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext
from juena_core.server.run_control import RunControl
from juena_core.server.streaming.processor import StreamEventProcessor
from juena_core.server.utils import langchain_to_chat_message
from tests import test_neutron_notes as chat

PAGE = "https://mlz-garching.de/kws-2"
SEARCH = [("tavily_search", {"query": "KWS-2"})]


@tool
async def tavily_search(query: str) -> dict:
    """Return one page."""
    return {"query": query, "results": [{"url": PAGE, "content": "2.8 to 20 Å"}]}


def _report(finding: str):
    return [("SpecialistReport", {"status": "completed", "finding": finding})]


async def _answers(monkeypatch, search, specialist, questions=1, control=None) -> tuple[list[bool], list[bool], list[str]]:
    """Run a chat and return the marks sent live, the stored marks and the supervisor's last instructions."""
    monkeypatch.setattr(chat, "tavily_search", search)
    turns = [turn for number in range(questions) for turn in (chat._ask(f"Question {number}?"), f"Answer {number}.")]
    supervisor = chat._scripted(*turns)
    graph = chat._supervisor(monkeypatch, supervisor, chat._scripted(*specialist), extra=[UncheckedAnswerMiddleware()])
    thread = str(uuid4())
    context = RuntimeModelContext(
        provider="blablador", model="fake", user_id=chat.USER, thread_id=thread, level="balanced",
        control=control,
    )
    config = {"configurable": {"thread_id": thread, "user_id": chat.USER}}
    sent = []
    for number in range(questions):
        question = f"Question {number}?"
        processor = StreamEventProcessor(graph, config, str(uuid4()), question)
        async for event in graph.astream(
            {"messages": [("user", question)]}, config, context=context,
            stream_mode=["updates", "messages", "custom"], subgraphs=True,
        ):
            sent += [
                e["content"] async for e in processor.process_event(event)
                if e["type"] == "message" and e["content"]["type"] == "ai"
            ]
    state = (await graph.aget_state(config)).values
    stored = [langchain_to_chat_message(m) for m in state["messages"] if isinstance(m, AIMessage) and m.text]
    assert [m["content"] for m in sent] == [m.content for m in stored] == [f"Answer {n}." for n in range(questions)]
    return (
        [m["response_metadata"].get(UNCHECKED_KEY, False) for m in sent],
        [m.response_metadata.get(UNCHECKED_KEY, False) for m in stored],
        [m[0].text for m in supervisor.received[1::2]],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("search", "steps", "unchecked"), [
    (tavily_search, [_report("4.5 to 20 Å")], True),
    # The real tool without a saved key returns an error.
    (real_search, [SEARCH, _report("4.5 to 20 Å")], True),
    (tavily_search, [SEARCH, _report(f"2.8 to 20 Å ({PAGE})")], False),
])
async def test_an_answer_is_marked_only_when_no_page_was_found(monkeypatch, search, steps, unchecked):
    live, stored, instructions = await _answers(monkeypatch, search, steps)

    assert live == stored == [unchecked]
    assert ("comes from memory and was not checked" in instructions[0]) is unchecked


@pytest.mark.asyncio
@pytest.mark.parametrize(("address", "unchecked"), [(PAGE, False), ("https://made-up.org/kws-2", True)])
async def test_a_follow_up_counts_as_checked_when_its_page_was_read_before(monkeypatch, address, unchecked):
    """The specialist's notes keep the address, so it need not search again."""
    live, stored, _ = await _answers(monkeypatch, tavily_search, [
        SEARCH, _report(f"2.8 to 20 Å ({PAGE})"), _report(f"As before, 2.8 to 20 Å [MLZ]({address})."),
    ], questions=2)

    assert live == stored == [False, unchecked]


@pytest.mark.asyncio
async def test_repeating_an_address_from_memory_does_not_make_it_checked(monkeypatch):
    live, stored, _ = await _answers(monkeypatch, tavily_search, [
        _report(f"4.5 to 20 Å ({PAGE})"), _report(f"As before, 4.5 to 20 Å ({PAGE})."),
    ], questions=2)

    assert live == stored == [True, True]


@pytest.mark.asyncio
async def test_guidance_sent_while_the_answer_runs_keeps_the_mark(monkeypatch):
    control = RunControl(thread_id="chat", user_id=chat.USER)

    @tool("tavily_search")
    async def failing_search(query: str) -> str:
        """Fail, while the user sends guidance."""
        control.steer("1", "In nm, please")
        return "The search failed."

    live, stored, _ = await _answers(monkeypatch, failing_search, [SEARCH, _report("0.45 to 2 nm")], control=control)

    assert control.snapshot()["instructions"][0]["status"] == "applied"
    assert live == stored == [True]


@pytest.mark.parametrize(("path", "status", "marked"), [
    ("/workspace/uploads/paper.md", "success", False),
    ("/workspace/uploads", "error", True),
    ("/findings/neutron-research.md", "success", True),
])
def test_a_file_of_the_user_is_a_source(path, status, marked):
    update = NoSourceMiddleware().after_agent({"messages": [
        HumanMessage("What does the paper say?"),
        AIMessage("", tool_calls=[{"name": "read_file", "args": {"file_path": path}, "id": "1"}]),
        ToolMessage("text", name="read_file", tool_call_id="1", status=status),
        AIMessage("Report"),
    ]}, None)

    assert (update is not None) is marked
    if marked:
        assert update["messages"][0].text == f"Report\n\n{NO_SOURCE}"


@pytest.mark.asyncio
async def test_a_background_report_carries_the_line_too(monkeypatch):
    job = chat._specialist(monkeypatch, chat._scripted(_report("4.5 to 20 Å")), unattended=True)["runnable"]

    result = await job.ainvoke(
        {"messages": [("user", "Survey.")]},
        context=RuntimeModelContext(provider="blablador", model="fake", user_id=chat.USER),
    )

    assert result["messages"][-1].text.endswith(NO_SOURCE)
