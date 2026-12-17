"""Conversations get a name from the fast model, and the user's own name wins."""

from __future__ import annotations

import dataclasses
import json
import os
from functools import partial
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from langchain_openai import ChatOpenAI

import juena_core.config as core_config
from juena.server import chat_names
from juena_core.schema.server import ChatMessage
from juena_core.server.database.checkpointer import checkpointer_lifespan
from juena_core.server.database.connection import database_lifespan, get_session_factory
from juena_core.server.database.models import Chat
from juena_core.server.identity import create_auth_session, upsert_principal

CHAT = [
    ChatMessage(type="human", content="How large are these micelles?"),
    ChatMessage(type="ai", content="I look at the curve."),
    ChatMessage(type="ai", content="Their radius is 4 nm."),
]


@pytest.fixture
def blablador(monkeypatch):
    """The real model client, with Blablador's answer put in. Returns what was asked and the answer."""
    asked: list[httpx.Request] = []
    answer = {"text": "Size of micelles"}

    def reply(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "openai/gpt-oss-120b",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer["text"]}, "finish_reason": "stop"}],
        })

    client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    monkeypatch.setattr(chat_names, "ChatOpenAI", partial(ChatOpenAI, http_async_client=client))
    monkeypatch.setattr(chat_names, "personal_key", AsyncMock(return_value="fake-key"))
    return asked, answer


@pytest.mark.asyncio
async def test_the_fast_model_reads_the_question_and_the_last_answer(blablador) -> None:
    asked, _ = blablador
    assert await chat_names.suggest_name("alice", CHAT) == "Size of micelles"
    assert asked[0].headers["authorization"] == "Bearer fake-key"
    body = json.loads(asked[0].content)
    assert body["model"] == "alias-fast"
    conversation = body["messages"][-1]["content"]
    assert "How large are these micelles?" in conversation and "Their radius is 4 nm." in conversation
    assert "I look at the curve." not in conversation


@pytest.mark.asyncio
@pytest.mark.parametrize(("reply", "name"), [
    ('"Protein‑polymer complexes."', "Protein-polymer complexes"),
    ("\n\n**SANS vs\nSAXS**", "SANS vs SAXS"),
    ("NONE", None),
    ("\n\nNone.", None),
    (None, None),
    ("The sea is wide and deep. " * 10, None),
])
async def test_only_a_usable_name_is_taken(blablador, reply, name) -> None:
    blablador[1]["text"] = reply
    assert await chat_names.suggest_name("alice", CHAT) == name


@pytest.mark.asyncio
async def test_an_empty_conversation_asks_no_model(blablador) -> None:
    assert await chat_names.suggest_name("alice", []) is None
    assert blablador[0] == []


@pytest_asyncio.fixture
async def browser(monkeypatch):
    """Alice's browser, her unnamed conversation, and a way to read its title."""
    dsn = os.getenv("JUENA_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("set JUENA_TEST_DATABASE_URL to run Postgres integration tests")
    monkeypatch.setattr(core_config, "_settings", dataclasses.replace(core_config.settings(), DATABASE_URL=dsn))
    app = FastAPI()
    app.include_router(chat_names.router)
    async with database_lifespan(), checkpointer_lifespan():
        async with get_session_factory()() as session:
            alice, bob = [await upsert_principal(session, subject=str(uuid4()), issuer="urn:test:names") for _ in range(2)]
            token = await create_auth_session(session, alice)
            mine, other = str(uuid4()), str(uuid4())
            session.add_all([Chat(thread_id=mine, user_id=alice.id, agent_id="juena"),
                             Chat(thread_id=other, user_id=bob.id, agent_id="juena")])
            await session.commit()

        async def title(new: str | None = None) -> str:
            async with get_session_factory()() as session:
                chat = await session.get(Chat, mine)
                if new:
                    chat.title = new
                    await session.commit()
                return chat.title

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://localhost:8080",
                                     cookies={"juena_session": token}) as client:
            yield client, mine, other, title


@pytest.mark.asyncio
async def test_a_conversation_is_named_once(browser, monkeypatch) -> None:
    client, mine, _, title = browser
    suggest = AsyncMock(side_effect=[None, RuntimeError("Blablador is away"), "Size of micelles"])
    monkeypatch.setattr(chat_names, "suggest_name", suggest)
    for named in (False, False, True, False):
        answer = await client.post(f"/chats/{mine}/name")
        assert (answer.status_code, answer.json()) == (200, {"named": named})
    assert suggest.await_count == 3
    assert await title() == "Size of micelles"


@pytest.mark.asyncio
async def test_a_name_typed_meanwhile_stays(browser, monkeypatch) -> None:
    client, mine, _, title = browser

    async def slow_model(*_args) -> str:
        await title("My own name")
        return "Size of micelles"

    monkeypatch.setattr(chat_names, "suggest_name", slow_model)
    assert (await client.post(f"/chats/{mine}/name")).json() == {"named": False}
    assert await title() == "My own name"


@pytest.mark.asyncio
async def test_only_the_owner_can_ask(browser, monkeypatch) -> None:
    client, _, other, _ = browser
    monkeypatch.setattr(chat_names, "suggest_name", AsyncMock(side_effect=AssertionError("not for others")))
    assert (await client.post(f"/chats/{other}/name")).status_code == 404
    client.cookies.clear()
    assert (await client.post(f"/chats/{other}/name")).status_code == 401
