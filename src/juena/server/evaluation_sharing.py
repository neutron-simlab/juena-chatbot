"""Whether a user includes their chats in JüNA's evaluations, and deleting them again.

A user turns this on or off in My profile. Only the runs of users who turned it
on are sent to Langfuse (`juena.server.tracing` holds the list the tracing hook
reads). Turning it off deletes what Langfuse already has of that user: every
trace from the moment they turned it on until the moment they turned it off.

The deletion survives a restart: it is written to ``trace_deletions`` in the
same transaction that turns sharing off, and a background task works through
that table. Each deletion searches Langfuse twice, right away and 15 minutes
later, because JüNA's spans reach Langfuse's search through a queue that can
take several minutes.
"""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, UTC
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from juena.core.config import global_config
from juena.server import tracing
from juena.server.database.models import EvaluationShare, TraceDeletion
from juena_core.log import get_logger, security_event
from juena_core.server.database.connection import get_db_session, get_session_factory
from juena_core.server.database.models import User, utc_now
from juena_core.server.identity import Principal, session_principal

__all__ = ["NOTICE_VERSION", "evaluation_sharing_lifespan", "evaluation_status", "router"]

logger = get_logger(__name__)

router = APIRouter(prefix="/auth/me/evaluation", tags=["profile"])

#: The wording of the profile text users agree to. Raise it when the text
#: promises something new: earlier agreements then no longer count.
NOTICE_VERSION = 1
#: Searches per deletion: right away, and once more for late spans.
DELETION_PASSES = 2
#: Langfuse's search can lag up to about 10 minutes behind what was sent.
SECOND_PASS_DELAY = timedelta(minutes=15)
#: When a failed pass, for example with Langfuse down, is tried again.
RETRY_DELAY = timedelta(minutes=5)
#: How often the background task looks for due passes when nobody wakes it.
CHECK_SECONDS = 60.0
#: The most trace ids Langfuse deletes in one request.
DELETE_BATCH = 1000

#: Wakes the deletion task when a user turns sharing off. Made when the
#: server starts: an event belongs to the event loop that first waits on it.
_wake: asyncio.Event | None = None


class SharingInput(BaseModel):
    """What My profile sends when the checkbox changes."""

    model_config = ConfigDict(extra="forbid")
    sharing: bool


async def evaluation_status(session: AsyncSession, user_id: UUID) -> dict:
    """Return whether the user shares their chats, for `/auth/me` and My profile.

    Args:
        session: Database session.
        user_id: The user.

    Returns:
        ``available``: whether this server records anything at all
        (``LANGFUSE_TRACING``). ``sharing``: whether the user agreed to the
        current wording. ``since``: when they turned it on, or None.
    """

    row = await session.get(EvaluationShare, user_id)
    sharing = row is not None and row.notice_version == NOTICE_VERSION
    return {
        "available": global_config.LANGFUSE_TRACING,
        "sharing": sharing,
        "since": row.shared_since.isoformat() if sharing else None,
    }


@router.put("")
async def set_sharing(payload: SharingInput, response: Response,
                      user: Principal = Depends(session_principal),
                      session: AsyncSession = Depends(get_db_session)) -> dict:
    """Turn sharing on or off for the signed-in user.

    Turning it on takes effect from the user's next run. Turning it off
    takes effect at once, also for a run in progress, and deletes what
    Langfuse already has of the user.

    Args:
        payload: The new setting.
        response: Used to forbid caching.
        user: The signed-in user.
        session: Database session.

    Returns:
        The user's setting, as :func:`evaluation_status` gives it.

    Raises:
        HTTPException: 409 when this server records nothing
            (``LANGFUSE_TRACING`` is off).
    """

    response.headers["Cache-Control"] = "no-store"
    if not global_config.LANGFUSE_TRACING:
        raise HTTPException(409, {"code": "evaluation_unavailable",
                                  "message": "This JüNA server does not record chats for evaluation."})
    user_id = str(user.id)
    # One change at a time per user, so two tabs cannot both act on the same row.
    await session.scalar(select(User.id).where(User.id == user.id).with_for_update())
    row = await session.get(EvaluationShare, user.id)
    if payload.sharing:
        if row is None:
            row = EvaluationShare(user_id=user.id, shared_since=utc_now())
            session.add(row)
        # An earlier agreement keeps its start, so a later deletion still
        # covers what was recorded under it.
        changed = row.notice_version != NOTICE_VERSION
        row.notice_version = NOTICE_VERSION
        await session.commit()
        # Only once the agreement is saved.
        tracing.start_sharing(user_id)
        if changed:
            security_event("evaluation.sharing_on", user_id=user.id)
    elif row is not None:
        # Before saving: if the save fails, the user is left out rather than in.
        tracing.stop_sharing(user_id)
        now = utc_now()
        session.add(TraceDeletion(
            pseudonym=tracing.user_pseudonym(user_id),
            shared_from=row.shared_since,
            shared_until=now,
            next_pass_at=now,
            passes_left=DELETION_PASSES,
        ))
        await session.delete(row)
        await session.commit()
        security_event("evaluation.sharing_off", user_id=user.id)
        if _wake is not None:
            _wake.set()
    return await evaluation_status(session, user.id)


def _langfuse_time(moment: datetime) -> str:
    """The moment as Langfuse reads it: UTC, to the millisecond."""

    return moment.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


async def delete_traces(api: httpx.AsyncClient, deletion: TraceDeletion) -> int:
    """Delete every trace of one sharing period from Langfuse.

    The search covers the sharing period to the millisecond, as Langfuse
    stores times; its end is exclusive, so it is moved on by one
    millisecond. A user who turns sharing on again keeps the records of
    their new period.

    Args:
        api: A client for Langfuse's public API (``…/api/public``) with the
            project's keys.
        deletion: The sharing period.

    Returns:
        How many traces were asked to be deleted. Langfuse deletes them in
        the background.

    Raises:
        httpx.HTTPError: Langfuse could not be reached or refused a request.
    """

    params = {
        "userId": deletion.pseudonym,
        "fromStartTime": _langfuse_time(deletion.shared_from),
        "toStartTime": _langfuse_time(deletion.shared_until + timedelta(milliseconds=1)),
        "fields": "core",
        "limit": "1000",
    }
    trace_ids: set[str] = set()
    while True:
        answer = await api.get("/v2/observations", params=params)
        answer.raise_for_status()
        page = answer.json()
        trace_ids.update(observation["traceId"] for observation in page["data"] if observation.get("traceId"))
        cursor = (page.get("meta") or {}).get("cursor")
        if not cursor:
            break
        params["cursor"] = cursor
    ordered = sorted(trace_ids)
    for start in range(0, len(ordered), DELETE_BATCH):
        answer = await api.request("DELETE", "/traces", json={"traceIds": ordered[start:start + DELETE_BATCH]})
        answer.raise_for_status()
    return len(ordered)


async def run_due_deletions(api: httpx.AsyncClient) -> None:
    """Run every search-and-delete pass that is due, once.

    A pass that fails is tried again after ``RETRY_DELAY``. After its last
    pass a deletion is removed from the table.

    Args:
        api: A client for Langfuse's public API with the project's keys.
    """

    async with get_session_factory()() as session:
        due = (await session.scalars(
            select(TraceDeletion).where(TraceDeletion.next_pass_at <= utc_now()).order_by(TraceDeletion.next_pass_at)
        )).all()
        for deletion in due:
            try:
                count = await delete_traces(api, deletion)
            except httpx.HTTPError as error:
                deletion.next_pass_at = utc_now() + RETRY_DELAY
                logger.warning("evaluation.deletion_failed error_class=%s", type(error).__name__)
            else:
                deletion.passes_left -= 1
                logger.info("evaluation.deletion_pass traces=%d passes_left=%d", count, deletion.passes_left)
                if deletion.passes_left <= 0:
                    await session.delete(deletion)
                else:
                    deletion.next_pass_at = utc_now() + SECOND_PASS_DELAY
            await session.commit()


def langfuse_api() -> httpx.AsyncClient:
    """A client for this server's Langfuse public API, with the project's keys.

    Returns:
        The client; the caller closes it.
    """

    return httpx.AsyncClient(
        base_url=f"{(global_config.LANGFUSE_BASE_URL or '').rstrip('/')}/api/public",
        auth=(global_config.LANGFUSE_PUBLIC_KEY or "", global_config.LANGFUSE_SECRET_KEY or ""),
        timeout=60,
    )


async def _keep_deleting(wake: asyncio.Event) -> None:
    async with langfuse_api() as api:
        while True:
            # Cleared first, so a deletion added while the passes run is not missed.
            wake.clear()
            try:
                await run_due_deletions(api)
            except Exception as error:  # noqa: BLE001 - the task must outlive a database outage
                logger.warning("evaluation.deletion_failed error_class=%s", type(error).__name__)
            try:
                await asyncio.wait_for(wake.wait(), timeout=CHECK_SECONDS)
            except TimeoutError:
                pass


async def load_sharing_users(session: AsyncSession) -> int:
    """Put every user who agreed to the current wording on the tracing list.

    Args:
        session: Database session.

    Returns:
        How many users share their chats.
    """

    user_ids = (await session.scalars(
        select(EvaluationShare.user_id).where(EvaluationShare.notice_version == NOTICE_VERSION)
    )).all()
    for user_id in user_ids:
        tracing.start_sharing(str(user_id))
    return len(user_ids)


@asynccontextmanager
async def evaluation_sharing_lifespan() -> AsyncIterator[None]:
    """Load who shares their chats, and delete traces while the server is up.

    Does nothing when ``LANGFUSE_TRACING`` is off: then nothing is recorded,
    and pending deletions wait until it is on again. It must start before
    background research, so a research job recovered after a restart is
    traced only if its user shares.

    Yields:
        Nothing; the server runs inside this block.
    """

    global _wake
    if not global_config.LANGFUSE_TRACING:
        yield
        return
    async with get_session_factory()() as session:
        count = await load_sharing_users(session)
    logger.info("evaluation.sharing_loaded users=%d", count)
    _wake = asyncio.Event()
    task = asyncio.create_task(_keep_deleting(_wake), name="trace-deletions", context=contextvars.Context())
    try:
        yield
    finally:
        _wake = None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
