"""The neutron specialist's notes, through the real supervisor and specialist graphs."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from deepagents.backends.utils import create_file_data, file_data_to_string
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from pydantic import Field

from juena.agents import personal_tools
from juena.agents.specialists.neutron_research import agent as neutron_agent
from juena.agents.specialists.neutron_research import tools as neutron_tools
from juena.agents.specialists.neutron_research.notes import NOTES_PATH
from juena_core.agents.backends import build_supervisor_backend
from juena_core.agents.specialist_runtime import build_supervisor_middleware
from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext, RuntimeModelMiddleware

USER = str(uuid4())
REPORT = ("SpecialistReport", {"status": "completed", "finding": "Deuterium scatters differently."})


@tool
async def tavily_search(query: str) -> str:
    """Return a search excerpt."""
    return query


@tool
async def tavily_extract(url: str, query: str | None = None) -> str:
    """Return a page."""
    return url


class ScriptedModel(FakeMessagesListChatModel):
    """Answers from a list and remembers what it was sent."""

    received: list[list[Any]] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.received.append(messages)
        return super()._generate(messages, *args, **kwargs)


def _scripted(*turns) -> ScriptedModel:
    return ScriptedModel(responses=[
        AIMessage(turn) if isinstance(turn, str) else AIMessage("", tool_calls=[
            {"name": name, "args": args, "id": uuid4().hex} for name, args in turn
        ])
        for turn in turns
    ])


def _write(text: str, path: str = NOTES_PATH):
    return ("write_file", {"file_path": path, "content": text})


def _ask(objective: str):
    return [("task", {"description": objective, "subagent_type": neutron_agent.NEUTRON_RESEARCH_SPECIALIST_NAME})]


def _specialist(monkeypatch, model, **kwargs):
    monkeypatch.setattr(neutron_agent, "build_chat_model", lambda **_kwargs: model)
    monkeypatch.setattr(neutron_tools, "tavily_extract", tavily_extract)
    monkeypatch.setattr(personal_tools, "personal_key", AsyncMock(return_value="fake-key"))
    return neutron_agent.build_neutron_research_specialist(
        tavily_tool=tavily_search, summarizer_model=model, fallback_models=[], **kwargs,
    )


def _supervisor(monkeypatch, supervisor, specialist, extra=()):
    """Build the real supervisor around the neutron specialist, both with scripted models."""
    store = InMemoryStore()
    middleware = build_supervisor_middleware(
        backend=build_supervisor_backend(store), summarizer_model=supervisor, fallback_models=[],
        subagents=[_specialist(monkeypatch, specialist)], extra=extra,
    )
    return create_agent(
        model=supervisor, tools=[], context_schema=RuntimeModelContext, checkpointer=InMemorySaver(), store=store,
        # It would replace the scripted supervisor model by a real one.
        middleware=[m for m in middleware if not isinstance(m, RuntimeModelMiddleware)],
    )


async def _chat(monkeypatch, supervisor, specialist, questions=("First?", "Second?")) -> dict[str, Any]:
    """Run the questions in one chat and return the supervisor's final state."""
    graph = _supervisor(monkeypatch, supervisor, specialist)
    thread = str(uuid4())
    context = RuntimeModelContext(provider="blablador", model="fake", user_id=USER, thread_id=thread, level="balanced")
    config = {"configurable": {"thread_id": thread, "user_id": USER}}
    for question in questions:
        await graph.ainvoke({"messages": [("user", question)]}, config, context=context)
    return (await graph.aget_state(config)).values


@pytest.mark.asyncio
@pytest.mark.parametrize("tag", ["", "[physics] ", "[source] "])
async def test_the_next_question_starts_with_the_notes_and_replaces_them(monkeypatch, tag):
    """The notes are written in the same step as the report, for every kind of question."""
    specialist = _scripted([_write("b_D = 6.67 fm {NIST}"), REPORT], [_write("Both questions"), REPORT])
    supervisor = _scripted(_ask(f"{tag}First?"), "One.", _ask(f"{tag}Second?"), "Two.")

    state = await _chat(monkeypatch, supervisor, specialist)

    first, second = specialist.received
    assert not any("your_notes" in m.text for m in first)
    assert [m.type for m in second] == ["system", "human", "human"]
    assert second[1].text.startswith(f"{tag}Second?")
    assert "<your_notes>\nb_D = 6.67 fm {NIST}\n</your_notes>" in second[2].text
    assert {path: file_data_to_string(data) for path, data in state["files"].items()} == {NOTES_PATH: "Both questions"}


@pytest.mark.asyncio
async def test_the_notes_are_the_only_file_even_after_much_work(monkeypatch):
    """The server saves a copy of a long run's report only when the specialist wrote nothing."""
    searches = [("tavily_search", {"query": str(i)}) for i in range(3)]

    with_notes = await _chat(
        monkeypatch, _scripted(_ask("First?"), "One."), _scripted(searches, [_write("Notes"), REPORT]), ["First?"],
    )
    without = await _chat(monkeypatch, _scripted(_ask("First?"), "One."), _scripted(searches, [REPORT]), ["First?"])

    assert list(with_notes["files"]) == [NOTES_PATH]
    assert list(without["files"]) == ["/findings/deuterium-scatters-differently.md"]


@pytest.mark.asyncio
async def test_only_the_specialist_replaces_notes_and_nobody_replaces_other_findings(monkeypatch):
    survey = "/findings/survey.md"
    state = await _chat(
        monkeypatch,
        _scripted(_ask("First?"), [_write("The supervisor's version")], "One."),
        _scripted([_write("Notes"), _write("Survey", survey)], [_write("Another survey", survey)], [REPORT]),
        ["First?"],
    )

    assert {path: file_data_to_string(data) for path, data in state["files"].items()} == {
        NOTES_PATH: "Notes", survey: "Survey",
    }
    refusal = next(m for m in state["messages"] if m.type == "tool" and m.name == "write_file")
    assert "Only specialists write to /findings/" in refusal.text


@pytest.mark.asyncio
async def test_a_background_job_leaves_the_notes_of_the_chat_alone(monkeypatch):
    model = _scripted([_write("From the job")], [REPORT])
    job = _specialist(monkeypatch, model, unattended=True)["runnable"]

    result = await job.ainvoke(
        {"messages": [("user", "Survey the field.")], "files": {NOTES_PATH: create_file_data("From the chat")}},
        context=RuntimeModelContext(provider="blablador", model="fake", user_id=USER),
    )

    assert file_data_to_string(result["files"][NOTES_PATH]) == "From the chat"
    assert not any("your_notes" in m.text for m in model.received[0])
