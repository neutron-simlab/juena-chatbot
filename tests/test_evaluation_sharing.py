"""Including one's chats in JüNA's evaluations, and deleting them again.

Against a real PostgreSQL (`./juena test-integration`). Langfuse is a
stand-in that answers the two calls the deletion makes.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
from datetime import datetime, timedelta
from urllib.parse import parse_qs
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import delete, select

import juena_core.config as core_config
from juena.core.config import global_config
from juena.server import evaluation_sharing, tracing
from juena.server.auth.endpoints import router as auth_router
from juena.server.database.models import TraceDeletion
from juena.server.evaluation_sharing import router
from juena_core.server.database.connection import database_lifespan, get_session_factory
from juena_core.server.database.models import utc_now
from juena_core.server.identity import create_auth_session, upsert_principal
from juena_core.server.service import BrowserOriginGuard


@pytest_asyncio.fixture
async def profile(monkeypatch):
    """Alice's browser on My profile, on a server that records chats for evaluation."""
    dsn = os.getenv("JUENA_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("set JUENA_TEST_DATABASE_URL to run Postgres integration tests")
    monkeypatch.setattr(core_config, "_settings", dataclasses.replace(core_config.settings(), DATABASE_URL=dsn))
    monkeypatch.setattr(global_config, "LANGFUSE_TRACING", True)
    monkeypatch.setattr(tracing, "_pseudonym_key", b"k" * 32)
    monkeypatch.setattr(tracing, "_sharing", set())
    app = FastAPI()
    app.include_router(auth_router)
    app.include_router(router)
    guarded = BrowserOriginGuard(app, allowed_origins={"http://localhost:9501"})
    async with database_lifespan():
        async with get_session_factory()() as session:
            await session.execute(delete(TraceDeletion))
            alice = await upsert_principal(session, subject=str(uuid4()), issuer="urn:test:evaluation")
            token = await create_auth_session(session, alice)
            await session.commit()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(guarded), base_url="http://localhost:8080",
                                     cookies={"juena_session": token}) as client:
            client.user_id = str(alice.id)
            yield client
        async with get_session_factory()() as session:
            await session.execute(delete(TraceDeletion))
            await session.commit()


class _Langfuse:
    """Langfuse's public API, as far as the deletion uses it."""

    def __init__(self, traces: dict[str, list[str]]) -> None:
        self.traces = traces  # pseudonym -> trace ids, one observation each
        self.searches: list[dict[str, str]] = []
        self.deleted: list[str] = []
        self.down = False
        self.page_size = 2

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"].startswith("Basic ")
        if self.down:
            return httpx.Response(503)
        if request.method == "GET" and request.url.path == "/api/public/v2/observations":
            query = {key: value[0] for key, value in parse_qs(request.url.query.decode()).items()}
            self.searches.append(query)
            found = self.traces.get(query["userId"], [])
            start = int(query.get("cursor", 0))
            page = found[start:start + self.page_size]
            more = start + self.page_size < len(found)
            return httpx.Response(200, json={
                "data": [{"id": f"o-{trace}", "traceId": trace} for trace in page],
                "meta": {"cursor": str(start + self.page_size)} if more else {},
            })
        if request.method == "DELETE" and request.url.path == "/api/public/traces":
            self.deleted.extend(json.loads(request.content)["traceIds"])
            return httpx.Response(200, json={"message": "Traces deleted"})
        return httpx.Response(404)

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url="http://langfuse.test/api/public", auth=("pk", "sk"),
                                 transport=httpx.MockTransport(self))


async def _evaluation(client: httpx.AsyncClient) -> dict:
    answer = await client.get("/auth/me")
    assert answer.status_code == 200
    return answer.json()["evaluation"]


async def _set(client: httpx.AsyncClient, sharing: bool) -> dict:
    answer = await client.put("/auth/me/evaluation", json={"sharing": sharing})
    assert answer.status_code == 200, answer.text
    assert answer.headers["cache-control"] == "no-store"
    return answer.json()


async def _deletions() -> list[TraceDeletion]:
    async with get_session_factory()() as session:
        return list((await session.scalars(select(TraceDeletion))).all())


@pytest.mark.asyncio
async def test_off_unless_turned_on(profile) -> None:
    assert await _evaluation(profile) == {"available": True, "sharing": False, "since": None}
    assert not tracing.is_sharing(profile.user_id)


@pytest.mark.asyncio
async def test_turning_it_on_traces_the_user_and_shows_since_when(profile) -> None:
    before = utc_now()
    setting = await _set(profile, True)

    assert setting["available"] and setting["sharing"]
    assert before <= datetime.fromisoformat(setting["since"]) <= utc_now()
    assert await _evaluation(profile) == setting
    assert tracing.is_sharing(profile.user_id)
    # Twice is the same as once: the start stays.
    assert await _set(profile, True) == setting


@pytest.mark.asyncio
async def test_turning_it_off_stops_tracing_and_queues_a_deletion_of_that_period(profile) -> None:
    since = datetime.fromisoformat((await _set(profile, True))["since"])

    assert await _set(profile, False) == {"available": True, "sharing": False, "since": None}

    assert not tracing.is_sharing(profile.user_id)
    [deletion] = await _deletions()
    assert deletion.pseudonym == tracing.user_pseudonym(profile.user_id)
    assert deletion.shared_from == since
    assert since < deletion.shared_until <= utc_now()
    assert deletion.passes_left == 2 and deletion.next_pass_at <= utc_now()
    # Off when already off deletes nothing more.
    await _set(profile, False)
    assert len(await _deletions()) == 1


@pytest.mark.asyncio
async def test_a_restart_loads_only_agreements_to_the_current_wording(profile, monkeypatch) -> None:
    await _set(profile, True)
    monkeypatch.setattr(tracing, "_sharing", set())

    async with get_session_factory()() as session:
        await evaluation_sharing.load_sharing_users(session)
    assert tracing.is_sharing(profile.user_id)

    # The profile text changed: the earlier agreement no longer counts.
    monkeypatch.setattr(evaluation_sharing, "NOTICE_VERSION", evaluation_sharing.NOTICE_VERSION + 1)
    monkeypatch.setattr(tracing, "_sharing", set())
    async with get_session_factory()() as session:
        await evaluation_sharing.load_sharing_users(session)
    assert not tracing.is_sharing(profile.user_id)
    assert (await _evaluation(profile))["sharing"] is False


@pytest.mark.asyncio
async def test_nothing_to_change_on_a_server_that_records_nothing(profile, monkeypatch) -> None:
    monkeypatch.setattr(global_config, "LANGFUSE_TRACING", False)

    assert (await _evaluation(profile))["available"] is False
    answer = await profile.put("/auth/me/evaluation", json={"sharing": True})
    assert answer.status_code == 409
    assert answer.json()["detail"]["code"] == "evaluation_unavailable"
    assert not tracing.is_sharing(profile.user_id)


@pytest.mark.asyncio
async def test_only_the_signed_in_user_and_only_the_setting(profile) -> None:
    extra = await profile.put("/auth/me/evaluation", json={"sharing": True, "user_id": str(uuid4())})
    assert extra.status_code == 422
    profile.cookies.clear()
    signed_out = await profile.put("/auth/me/evaluation", json={"sharing": True})
    assert signed_out.status_code == 401
    assert not tracing.is_sharing(profile.user_id)


@pytest.mark.asyncio
async def test_a_foreign_page_cannot_change_it_but_ours_and_a_script_can(profile) -> None:
    """Our page sends its Origin; `juena eval-run` sends none, as a script does."""
    foreign = await profile.put("/auth/me/evaluation", json={"sharing": True},
                                headers={"Origin": "http://elsewhere.example"})
    assert foreign.status_code == 403
    assert not tracing.is_sharing(profile.user_id)
    ours = await profile.put("/auth/me/evaluation", json={"sharing": True}, headers={"Origin": "http://localhost:9501"})
    assert ours.status_code == 200
    assert (await profile.put("/auth/me/evaluation", json={"sharing": False})).status_code == 200


@pytest.mark.asyncio
async def test_two_passes_delete_every_trace_of_the_period(profile) -> None:
    await _set(profile, True)
    await _set(profile, False)
    [deletion] = await _deletions()
    pseudonym = tracing.user_pseudonym(profile.user_id)
    langfuse = _Langfuse({pseudonym: ["t1", "t2", "t3"], "someone-else": ["t9"]})

    async with langfuse.client() as api:
        await evaluation_sharing.run_due_deletions(api)

        # Every page was read, and only this user's period was searched.
        assert sorted(langfuse.deleted) == ["t1", "t2", "t3"]
        assert [search.get("cursor") for search in langfuse.searches] == [None, "2"]
        search = langfuse.searches[0]
        assert search["userId"] == pseudonym
        assert search["fromStartTime"] == evaluation_sharing._langfuse_time(deletion.shared_from)
        assert search["toStartTime"] == evaluation_sharing._langfuse_time(
            deletion.shared_until + timedelta(milliseconds=1))
        [waiting] = await _deletions()
        assert waiting.passes_left == 1
        assert waiting.next_pass_at - utc_now() > timedelta(minutes=14)

        # Not due yet.
        await evaluation_sharing.run_due_deletions(api)
        assert len(langfuse.searches) == 2

        # A trace that was still on its way when the first pass ran.
        langfuse.traces[pseudonym] = ["t4"]
        await _make_due()
        await evaluation_sharing.run_due_deletions(api)
        assert sorted(langfuse.deleted) == ["t1", "t2", "t3", "t4"]
        assert await _deletions() == []


@pytest.mark.asyncio
async def test_a_failed_pass_is_tried_again_later(profile) -> None:
    await _set(profile, True)
    await _set(profile, False)
    langfuse = _Langfuse({tracing.user_pseudonym(profile.user_id): ["t1"]})
    langfuse.down = True

    async with langfuse.client() as api:
        await evaluation_sharing.run_due_deletions(api)
        [waiting] = await _deletions()
        assert waiting.passes_left == 2
        assert timedelta(minutes=4) < waiting.next_pass_at - utc_now() <= timedelta(minutes=5)

        langfuse.down = False
        await _make_due()
        await evaluation_sharing.run_due_deletions(api)
        assert langfuse.deleted == ["t1"]


@pytest.mark.asyncio
async def test_turning_it_on_again_keeps_the_new_period(profile) -> None:
    await _set(profile, True)
    await _set(profile, False)
    again = datetime.fromisoformat((await _set(profile, True))["since"])

    [deletion] = await _deletions()
    # The search ends (exclusively) no later than the new period's first millisecond.
    search_end = evaluation_sharing._langfuse_time(deletion.shared_until + timedelta(milliseconds=1))
    assert search_end <= evaluation_sharing._langfuse_time(again)
    assert tracing.is_sharing(profile.user_id)


@pytest.mark.asyncio
async def test_the_server_deletes_after_a_restart_and_when_woken(profile, monkeypatch) -> None:
    """A deletion queued before a restart runs at start; one queued while up runs at once."""
    await _set(profile, True)
    await _set(profile, False)  # no server running: only queued
    pseudonym = tracing.user_pseudonym(profile.user_id)
    langfuse = _Langfuse({pseudonym: ["before-restart"]})
    monkeypatch.setattr(evaluation_sharing, "langfuse_api", langfuse.client)
    monkeypatch.setattr(evaluation_sharing, "CHECK_SECONDS", 3600)

    async with evaluation_sharing.evaluation_sharing_lifespan():
        await _until(lambda: langfuse.deleted == ["before-restart"])

        langfuse.traces[pseudonym] = ["while-up"]
        await _set(profile, True)
        await _set(profile, False)
        await _until(lambda: "while-up" in langfuse.deleted)


async def _make_due() -> None:
    async with get_session_factory()() as session:
        for deletion in (await session.scalars(select(TraceDeletion))).all():
            deletion.next_pass_at = utc_now()
        await session.commit()


async def _until(condition, seconds: float = 5) -> None:
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.02)
