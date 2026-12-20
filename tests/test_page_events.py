"""The React page's tests run on answers recorded from the real server code.

This test records them again and compares. When it fails, the server changed
what it sends: record the new version with

    JUENA_RECORD_EVENTS=1 ./juena test tests/test_page_events.py

and run `npm test` in `frontend/` to see whether the page still understands it.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from uuid import UUID

import httpx
import pytest

from juena_core.artifacts import set_artifact_store_for_tests
from juena_core.server.api import endpoints
from juena_core.server.chat import repository
from juena_core.server.run_control import TERMINAL

from .steering_fixture_api import start_fixture_api

RECORDING = Path(__file__).resolve().parents[1] / "frontend/tests/unit/recorded-events.json"
PORT = 19623


@pytest.fixture
def api(monkeypatch):
    """Run the fixture API and undo what it replaces in juena-core afterwards."""
    for name in ("get_agent", "ensure_owned_chat", "get_owned_chat", "prepare_code_chat_turn_inputs"):
        monkeypatch.setattr(endpoints, name, getattr(endpoints, name))
    server = start_fixture_api(port=PORT, research_seconds=1)
    monkeypatch.setattr(repository, "get_checkpointer", lambda: server.checkpointer)
    yield
    server.should_exit = True
    set_artifact_store_for_tests(None)


def _same_every_time(recording: dict) -> dict:
    """Replace ids and times, which differ in every run, by fixed ones."""
    text, ids = json.dumps(recording), {}
    number = lambda match: ids.setdefault(match[0], str(UUID(int=len(ids) + 1)))  # noqa: E731
    text = re.sub(r"[0-9a-f]{8}(?:-?[0-9a-f]{4}){3}-?[0-9a-f]{12}", number, text)
    return json.loads(re.sub(r'"\d{4}-\d\d-\d\dT[^"]+"', '"2026-01-01T00:00:00Z"', text))


def _specialist(event: dict) -> str | None:
    """The id of the ``task`` call whose specialist this event belongs to, if any.

    A specialist's own steps carry it as ``parent_tool_call_id``; the "Ran task"
    that ends the specialist's work carries it as ``tool_call_id``.
    """
    if event.get("parent_tool_call_id"):
        return event["parent_tool_call_id"]
    if event.get("tool") == "task" and event.get("phase") == "tool":
        return event["tool_call_id"]
    return None


def _one_specialist_after_the_other(events: list[dict]) -> list[dict]:
    """List the steps of specialists working at once one specialist at a time.

    Specialists work side by side, so whose step arrives first changes from run
    to run. Between two of JüNA's own events, this puts one specialist's steps
    first, then the next one's, each still in the order that specialist took them.
    """
    ordered, held = [], []
    for event in events:
        if _specialist(event):
            held.append(event)
        else:
            ordered += sorted(held, key=_specialist) + [event]  # sorted() keeps equal keys in their order
            held = []
    return ordered + sorted(held, key=_specialist)


@pytest.mark.asyncio
async def test_the_recorded_answers_are_what_the_server_sends_today(api) -> None:
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}/", timeout=20) as client:

        async def run(thread: str, path: str, body: dict, at_first_tool=None) -> list[dict]:
            """Read one answer to its end, acting once while its first tool runs."""
            events = []
            async with client.stream("POST", f"juena/{path}", json={"thread_id": thread, **body}) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    events.append(json.loads(line[5:]))
                    if events[-1].get("phase") == "tool_call" and at_first_tool:
                        run_id = next(event["run_id"] for event in events if event["type"] == "run")
                        action, instruction = at_first_tool
                        at_first_tool = None
                        (await client.post(f"threads/{thread}/runs/{run_id}/{action}", json=instruction)).raise_for_status()
            assert events[-1]["type"] == "run" and events[-1]["state"] in TERMINAL
            return events

        async def stored(thread: str) -> list[dict]:
            return [message.model_dump(mode="json") for message in await repository.load_thread_messages(thread)]

        asked = await run("question", "stream", {"message": "Please ask about fixture scope"},
                          ("steer", {"instruction_id": "correction-1", "text": "Use only the NeXus evidence"}))
        question = next(event for event in asked if event["type"] == "clarification_required")
        recording = {
            "question": {
                "events": asked,
                "resumed": await run("question", "resume", {
                    "interrupt_id": question["interrupt_id"], "kind": "clarification", "answer": "FAIR"}),
                "stored": await stored("question"),
            },
            "stop": {
                "events": await run("stop", "stream", {"message": "Research a slow fixture"}, ("stop", None)),
                "stored": await stored("stop"),
            },
            "plot": {
                "events": await run("plot", "stream", {"message": "Make a plot"}),
                "stored": await stored("plot"),
            },
            "failure": {
                "events": await run("failure", "stream", {"message": "Please fail"}),
                "stored": await stored("failure"),
            },
            "specialists": {
                "events": await run("specialists", "stream", {"message": "Ask two specialists"}),
            },
        }

    recording = _same_every_time(recording)
    if os.getenv("JUENA_RECORD_EVENTS"):
        RECORDING.write_text(json.dumps(recording, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    recorded = json.loads(RECORDING.read_text(encoding="utf-8"))
    for answer in (recording, recorded):
        answer["specialists"]["events"] = _one_specialist_after_the_other(answer["specialists"]["events"])
    assert recording == recorded, __doc__
