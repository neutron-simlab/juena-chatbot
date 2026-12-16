"""Email the administrator about new users and about problems on the server.

Nothing here makes a request wait: a sign-in or an error only leaves a note,
and one background task turns the notes into email. Problems are every error
the server writes to its log. They are collected, so a fault that repeats
every second still sends at most one email per hour.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta

from sqlalchemy import or_, update
from sqlalchemy.ext.asyncio import AsyncSession

from juena.core.config import global_config
from juena.server import mail
from juena.server.database.models import MailSettings
from juena_core.log import RedactingFormatter, current_request_id, get_logger, redact
from juena_core.server.database.connection import get_session_factory
from juena_core.server.database.models import utc_now
from juena_core.server.identity import Principal

logger = get_logger(__name__)

CHECK_SECONDS = 30
PROBLEM_EMAIL_INTERVAL = timedelta(hours=1)
MAX_PROBLEMS = 20

_new_users: list[str] = []


def new_user(user: Principal) -> None:
    """Note a first sign-in for the next alert.

    Args:
        user: The new user.
    """
    _new_users.append(f"{user.display_name or 'No name'} ({user.email or 'no email address'})")


def _describe(record: logging.LogRecord) -> str:
    """Say what went wrong without what a user wrote.

    An email leaves the server, and the log does not. JüNA's own messages hold
    no user content. Another library's message might, so only its fixed part
    is used, or the place in the code when there is no fixed part.
    """
    if record.name.startswith("juena."):
        text = redact(record.getMessage()).partition("\n")[0][:300]
    elif record.args:
        text = re.sub(r"%[-#0 +.\d]*[a-zA-Z]", "…", str(record.msg))[:300]
    else:
        text = f"Error in {record.funcName}"
    error = f" ({record.exc_info[0].__name__})" if record.exc_info and record.exc_info[0] else ""
    return f"{record.name}: {text}{error}"


class ProblemCollector(logging.Handler):
    """Keeps each different error once, with how often it happened."""

    def __init__(self) -> None:
        """Start empty, listening to errors only."""
        super().__init__(logging.ERROR)
        self._seen: dict[str, tuple[int, str]] = {}

    def emit(self, record: logging.LogRecord) -> None:
        """Note one error. Logging calls this, possibly from another thread.

        Args:
            record: The error.
        """
        if record.name == __name__:
            return  # an email that cannot be sent must not cause the next one
        self.add(_describe(record))

    def add(self, text: str) -> None:
        """Count one problem.

        Args:
            text: What went wrong.
        """
        with self.lock:
            count, request = self._seen.get(text, (0, current_request_id() or "-"))
            if count or len(self._seen) < MAX_PROBLEMS:
                self._seen[text] = (count + 1, request)

    @property
    def waiting(self) -> bool:
        """Whether anything was collected."""
        return bool(self._seen)

    def take(self) -> dict[str, tuple[int, str]]:
        """Return the collected errors and start again: text to count and first request id."""
        with self.lock:
            seen, self._seen = self._seen, {}
        return seen

    def listen(self) -> None:
        """Listen wherever core's log lines are written.

        Core gives most loggers a handler of their own, so one on the root
        logger would miss them. Called again and again, because some loggers
        appear only later; adding a handler twice has no effect.
        """
        for item in [logging.getLogger(), *logging.root.manager.loggerDict.values()]:
            if isinstance(item, logging.Logger) and any(
                isinstance(handler.formatter, RedactingFormatter) for handler in item.handlers
            ):
                item.addHandler(self)

    def stop(self) -> None:
        """Stop listening."""
        for item in [logging.getLogger(), *logging.root.manager.loggerDict.values()]:
            if isinstance(item, logging.Logger):
                item.removeHandler(self)


async def _send(settings: MailSettings, subject: str, text: str) -> None:
    try:
        await mail.send(settings, subject=subject, text=text, to=mail.split_addresses(settings.alert_recipients))
    except mail.MailError as error:
        logger.error("mail.failed subject=%r: %s", subject, error)


async def _may_send_problems(session: AsyncSession) -> bool:
    """Claim this hour's problem email. Only one claim per hour succeeds."""
    now = utc_now()
    claimed = await session.execute(
        update(MailSettings)
        .where(MailSettings.notify_problems, or_(
            MailSettings.problems_sent_at.is_(None),
            MailSettings.problems_sent_at <= now - PROBLEM_EMAIL_INTERVAL,
        ))
        .values(problems_sent_at=now)
    )
    await session.commit()
    return claimed.rowcount == 1


async def send_waiting(problems: ProblemCollector) -> None:
    """Send what was noted since the last time, as far as the settings allow.

    Args:
        problems: The collected errors.
    """
    async with get_session_factory()() as session:
        settings = await mail.mail_settings(session)
        if settings is None or not settings.notify_problems:
            problems.take()  # what nobody asked for is not sent later either
        users = _new_users.copy()
        _new_users.clear()
        if users and settings is not None and settings.notify_new_users:
            await _send(settings, "New JüNA user" if len(users) == 1 else f"{len(users)} new JüNA users",
                        "Signed in to JüNA for the first time:\n\n"
                        + "\n".join(f"- {user}" for user in users)
                        + f"\n\n{global_config.JUENA_PUBLIC_URL}\n")
        if problems.waiting and await _may_send_problems(session):
            seen = problems.take()
            await _send(settings, "JüNA has a problem" if len(seen) == 1 else f"JüNA has {len(seen)} problems",
                        "The JüNA server logged these errors:\n\n"
                        + "\n".join(f"- {text}\n  {count} time(s), first request {request}"
                                    for text, (count, request) in seen.items())
                        + "\n\nDetails, on the server:\n\n    sudo ./juena prod errors\n\n"
                        "The next email about problems is sent in one hour at the earliest.\n"
                        f"\n{global_config.JUENA_PUBLIC_URL}\n")


async def _keep_sending(problems: ProblemCollector) -> None:
    while True:
        problems.listen()
        try:
            await send_waiting(problems)
        except Exception:
            logger.exception("Unable to send alerts")
        await asyncio.sleep(CHECK_SECONDS)


@asynccontextmanager
async def mail_alerts_lifespan() -> AsyncIterator[None]:
    """Send alerts while the server is up, and one when it fails to start.

    It must be the first of the application's own start-up steps: only then
    does it see the others fail. It needs the database, so it cannot report
    that the database itself is missing.

    Yields:
        Nothing; the server runs inside this block.
    """
    problems = ProblemCollector()
    problems.listen()
    task = asyncio.create_task(_keep_sending(problems), name="mail-alerts", context=contextvars.Context())

    async def stop_task() -> None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    try:
        yield
    except Exception as error:
        # First, or the task could take this problem and be stopped while sending it.
        await stop_task()
        problems.add(f"JüNA could not start ({type(error).__name__})")
        try:
            await send_waiting(problems)
        except Exception:
            logger.exception("Unable to send alerts")
        raise
    finally:
        await stop_task()
        problems.stop()
