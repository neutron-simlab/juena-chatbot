"""Administrators, mail settings, announcements and alerts."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import socket
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import delete
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import juena_core.config as core_config
from juena.core.config import global_config
from juena.server import mail, mail_alerts, service  # service also sets up logging, as in production
from juena.server.admin_endpoints import router as admin_router
from juena.server.auth.endpoints import router as auth_router
from juena.server.database.models import Admin, MailSettings
from juena_core.log import bind_log_context, get_logger
from juena_core.server.database.connection import database_lifespan, get_session_factory
from juena_core.server.database.models import User
from juena_core.server.identity import create_auth_session, upsert_principal
from tests.mail_catcher import MailCatcher


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("localhost", 0))
        return probe.getsockname()[1]


@pytest.fixture
def catcher(tmp_path, monkeypatch):
    server = MailCatcher(tmp_path, _free_port())
    monkeypatch.setenv("SSL_CERT_FILE", str(server.certificate))
    server.start()
    yield server
    server.stop()


def _settings(port: int, **changes) -> MailSettings:
    return MailSettings(**{
        "id": 1, "server": "localhost", "port": port, "sender": "juena@fz-juelich.de",
        "alert_recipients": "admin@fz-juelich.de, second@fz-juelich.de",
        "notify_new_users": True, "notify_problems": True, **changes,
    })


# ---------------------------------------------------------------------------
# Sending
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_email_arrives_with_its_sender_subject_and_text(catcher) -> None:
    failed = await mail.send(_settings(catcher.port), subject="Wartung für JüNA", text="Grüße\n", to=["ada@example.org"])

    (message, recipients), = catcher.emails
    assert failed == []
    assert recipients == ["ada@example.org"]
    assert (message["From"], message["To"]) == ("JüNA <juena@fz-juelich.de>", "ada@example.org")
    assert (message["Subject"], message.get_content()) == ("Wartung für JüNA", "Grüße\n")
    assert message["Date"] and message["Message-ID"] and message["Auto-Submitted"] == "auto-generated"


@pytest.mark.asyncio
async def test_an_announcement_goes_out_in_groups_and_hides_the_recipients(catcher) -> None:
    users = [f"user{number}@example.org" for number in range(250)]
    catcher.refused = {"user7@example.org"}

    failed = await mail.send(_settings(catcher.port), subject="News", text="Hello", to=users, hide_recipients=True)

    assert failed == ["user7@example.org"]
    assert [len(recipients) for _, recipients in catcher.emails] == [99, 100, 50]
    assert not any("example.org" in str(message) for message, _ in catcher.emails)


@pytest.mark.asyncio
async def test_a_server_that_stops_halfway_names_who_got_nothing(catcher, monkeypatch) -> None:
    async def hang_up_after_the_first(server, session, envelope) -> str:
        catcher.emails.append((None, list(envelope.rcpt_tos)))
        return "250 OK" if len(catcher.emails) == 1 else "421 4.3.0 Closing"

    monkeypatch.setattr(catcher, "handle_DATA", hang_up_after_the_first)
    users = [f"user{number}@example.org" for number in range(150)]

    assert await mail.send(_settings(catcher.port), subject="News", text="Hello", to=users) == users[100:]


@pytest.mark.asyncio
async def test_each_failure_says_what_is_wrong(catcher, tmp_path, monkeypatch) -> None:
    async def reason(port: int) -> str:
        with pytest.raises(mail.MailError) as error:
            await mail.send(_settings(port), subject="Test", text="Test", to=["ada@example.org"])
        return str(error.value)

    catcher.refused = {"ada@example.org"}
    assert await reason(catcher.port) == "The mail server refused every recipient address."
    assert "cannot be reached" in await reason(_free_port())

    monkeypatch.delenv("SSL_CERT_FILE")
    assert "certificate" in await reason(catcher.port)

    plain = MailCatcher(tmp_path, _free_port(), encrypted=False)
    plain.start()
    try:
        assert "does not offer an encrypted connection" in await reason(plain.port)
    finally:
        plain.stop()
    assert plain.emails == []


# ---------------------------------------------------------------------------
# Collecting problems
# ---------------------------------------------------------------------------


@pytest.fixture
def problems():
    collector = mail_alerts.ProblemCollector()
    collector.listen()
    yield collector
    collector.stop()


def test_repeated_errors_are_counted_and_warnings_are_left_out(problems) -> None:
    logger = get_logger("juena.research.runner")
    problems.listen()
    with bind_log_context(request_id="research:1"):
        for _ in range(3):
            try:
                raise RuntimeError("SENTINEL what the user wrote")
            except RuntimeError:
                logger.exception("Unable to poll background research")
    logger.warning("Only a warning")

    assert problems.take() == {
        "juena.research.runner: Unable to poll background research (RuntimeError)": (3, "research:1"),
    }
    assert not problems.waiting


def test_a_library_error_keeps_no_text_that_could_come_from_a_user(problems) -> None:
    logger = logging.getLogger("some_library")
    logger.error("Cannot read %s after %.1f s", "SENTINEL-Ada.pdf", 2.5)
    logger.error("Cannot read SENTINEL-Ada.pdf")

    assert list(problems.take()) == [
        "some_library: Cannot read … after … s",
        "some_library: Error in test_a_library_error_keeps_no_text_that_could_come_from_a_user",
    ]


def test_an_email_that_cannot_be_sent_is_not_a_new_problem(problems) -> None:
    mail_alerts.logger.error("mail.failed")
    assert not problems.waiting


def test_only_so_many_different_problems_are_kept(problems) -> None:
    for number in range(mail_alerts.MAX_PROBLEMS + 5):
        problems.add(f"Problem {number}")
    problems.add("Problem 0")

    seen = problems.take()
    assert len(seen) == mail_alerts.MAX_PROBLEMS
    assert seen["Problem 0"][0] == 2


# ---------------------------------------------------------------------------
# With the database
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def database(monkeypatch):
    dsn = os.getenv("JUENA_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("set JUENA_TEST_DATABASE_URL to run Postgres integration tests")
    monkeypatch.setattr(core_config, "_settings", dataclasses.replace(core_config.settings(), DATABASE_URL=dsn))
    monkeypatch.setattr(global_config, "AUTH_DEV_BYPASS", False)
    monkeypatch.setattr(mail_alerts, "_new_users", [])
    async with database_lifespan():
        async with get_session_factory()() as session:
            # Other tests leave users behind, and an announcement goes to everyone.
            await session.execute(delete(User))
            await session.execute(delete(MailSettings))
            await session.commit()
        yield get_session_factory()


@pytest_asyncio.fixture
async def people(database):
    """A browser for an administrator and one for an ordinary user."""
    app = FastAPI()
    app.include_router(admin_router)
    app.include_router(auth_router)
    tokens = []
    async with database() as session:
        for name in ("admin", "user"):
            person = await upsert_principal(
                session, subject=str(uuid4()), issuer="urn:test:mail", email=f"{name}@example.org", display_name=name)
            tokens.append(await create_auth_session(session, person))
            if name == "admin":
                session.add(Admin(user_id=person.id))
        await session.commit()
    clients = [httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://localhost:8080",
                                 cookies={"juena_session": token}) for token in tokens]
    yield clients
    for client in clients:
        await client.aclose()


def _payload(port: int = 25, **changes) -> dict:
    return {"server": "localhost", "port": port, "sender": "juena@fz-juelich.de",
            "alert_recipients": "admin@fz-juelich.de", "notify_new_users": True, "notify_problems": True, **changes}


@pytest.mark.asyncio
async def test_only_an_administrator_gets_in(people) -> None:
    admin, user = people
    assert (await admin.get("/auth/me")).json()["is_admin"] is True
    assert (await user.get("/auth/me")).json()["is_admin"] is False

    for method, path, body in [
        ("GET", "/auth/admin/mail", None), ("PUT", "/auth/admin/mail", _payload()),
        ("POST", "/auth/admin/mail/test", None), ("POST", "/auth/admin/announcement", {"subject": "a", "text": "b"}),
    ]:
        assert (await user.request(method, path, json=body)).status_code == 403, path
        user.cookies, cookies = httpx.Cookies(), user.cookies
        assert (await user.request(method, path, json=body)).status_code == 401, path
        user.cookies = cookies


@pytest.mark.asyncio
async def test_the_fzj_server_is_suggested_until_settings_are_saved(people) -> None:
    admin, _ = people
    suggested = (await admin.get("/auth/admin/mail")).json()
    assert (suggested["configured"], suggested["server"], suggested["port"]) == (False, "mail.fz-juelich.de", 25)
    assert suggested["user_count"] == 2
    for path, body in [("/auth/admin/mail/test", None), ("/auth/admin/announcement", {"subject": "a", "text": "b"})]:
        assert (await admin.post(path, json=body)).status_code == 409

    saved = await admin.put("/auth/admin/mail", json=_payload(alert_recipients=" a@fz-juelich.de,b@fz-juelich.de "))
    assert saved.json() == (await admin.get("/auth/admin/mail")).json()
    assert saved.json() == {**_payload(alert_recipients="a@fz-juelich.de, b@fz-juelich.de"), "configured": True, "user_count": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize("changes", [
    {"sender": "juena@example.org"}, {"sender": "juena@fz-juelich.de.example.org"}, {"sender": "a@b@fz-juelich.de"},
    {"sender": "juena@sub.fz-juelich.de"}, {"sender": "x@example.org\r\nBcc: y@fz-juelich.de"},
    {"alert_recipients": ""}, {"alert_recipients": "admin"}, {"alert_recipients": "a@example.org, b"},
    {"server": "mail server"}, {"server": ""}, {"port": 0}, {"port": 70000},
])
async def test_settings_that_cannot_work_are_refused(people, changes) -> None:
    admin, _ = people
    assert (await admin.put("/auth/admin/mail", json=_payload(**changes))).status_code == 422
    assert (await admin.get("/auth/admin/mail")).json()["configured"] is False


@pytest.mark.asyncio
async def test_the_test_email_goes_to_the_administrator_only(people, catcher) -> None:
    admin, _ = people
    await admin.put("/auth/admin/mail", json=_payload(catcher.port))

    assert (await admin.post("/auth/admin/mail/test")).json() == {"sent": ["admin@fz-juelich.de"], "failed": []}
    assert [recipients for _, recipients in catcher.emails] == [["admin@fz-juelich.de"]]

    await admin.put("/auth/admin/mail", json=_payload(_free_port()))
    refused = await admin.post("/auth/admin/mail/test")
    assert refused.status_code == 502 and "cannot be reached" in refused.json()["detail"]


@pytest.mark.asyncio
async def test_an_announcement_reaches_active_users_with_an_address_once(people, catcher, database) -> None:
    async with database() as session:
        for email, active in [("USER@example.org", True), ("gone@example.org", False), (None, True), ("not an address", True)]:
            session.add(User(subject=str(uuid4()), issuer="urn:test:mail", email=email, is_active=active))
        await session.commit()
    admin, _ = people
    await admin.put("/auth/admin/mail", json=_payload(catcher.port))

    answer = await admin.post("/auth/admin/announcement", json={"subject": "Maintenance", "text": "Friday, 8 to 9."})

    (message, recipients), = catcher.emails
    assert sorted(address.lower() for address in recipients) == ["admin@example.org", "user@example.org"]
    assert answer.json() == {"sent": recipients, "failed": []}
    assert (message["Subject"], message.get_content().strip()) == ("Maintenance", "Friday, 8 to 9.")
    assert "example.org" not in str(message)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{"subject": " ", "text": "a"}, {"subject": "a\nBcc: x@example.org", "text": "a"}, {"subject": "a", "text": " \n"}])
async def test_an_empty_or_forged_announcement_is_refused(people, body) -> None:
    admin, _ = people
    assert (await admin.post("/auth/admin/announcement", json=body)).status_code == 422


async def _save(database, settings: MailSettings) -> None:
    async with database() as session:
        await session.merge(settings)
        await session.commit()


@pytest.mark.asyncio
async def test_a_first_sign_in_is_reported_and_a_second_is_not(database, catcher, monkeypatch) -> None:
    await _save(database, _settings(catcher.port))
    monkeypatch.setattr(global_config, "AUTH_DEV_BYPASS", True)
    app = FastAPI()
    app.include_router(auth_router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://localhost:8080") as browser:
        for _ in range(2):
            assert (await browser.get("/auth/dev-login")).status_code == 303

    await mail_alerts.send_waiting(mail_alerts.ProblemCollector())
    await mail_alerts.send_waiting(mail_alerts.ProblemCollector())

    (message, recipients), = catcher.emails
    assert recipients == ["admin@fz-juelich.de", "second@fz-juelich.de"]
    assert message["Subject"] == "New JüNA user"
    assert "- Local Developer (dev@localhost)" in message.get_content()


@pytest.mark.asyncio
async def test_problems_are_sent_once_an_hour_also_after_a_restart(database, catcher, monkeypatch) -> None:
    await _save(database, _settings(catcher.port))
    collector = mail_alerts.ProblemCollector()
    collector.add("First")
    await mail_alerts.send_waiting(collector)
    restarted = mail_alerts.ProblemCollector()
    restarted.add("Second")
    await mail_alerts.send_waiting(restarted)
    assert len(catcher.emails) == 1
    # Saving the settings again must not start a new hour.
    await _save(database, _settings(catcher.port))
    await mail_alerts.send_waiting(restarted)
    assert len(catcher.emails) == 1

    monkeypatch.setattr(mail_alerts, "utc_now", lambda now=mail_alerts.utc_now() + mail_alerts.PROBLEM_EMAIL_INTERVAL: now)
    await mail_alerts.send_waiting(restarted)

    texts = [message.get_content() for message, _ in catcher.emails]
    assert len(texts) == 2 and "- First\n" in texts[0] and "- Second\n" in texts[1]
    assert "sudo ./juena prod errors" in texts[0]


@pytest.mark.asyncio
async def test_problems_wait_until_the_database_is_back(database, catcher, monkeypatch) -> None:
    await _save(database, _settings(catcher.port))
    collector = mail_alerts.ProblemCollector()
    collector.add("Lost connection")
    with monkeypatch.context() as outage:
        outage.setattr(mail_alerts, "get_session_factory", lambda: async_sessionmaker(create_async_engine("postgresql+psycopg://localhost:1/none")))
        with pytest.raises(OperationalError):
            await mail_alerts.send_waiting(collector)

    await mail_alerts.send_waiting(collector)

    assert "Lost connection" in catcher.emails[0][0].get_content()


@pytest.mark.asyncio
async def test_alerts_that_are_off_are_not_sent_later(database, catcher) -> None:
    await _save(database, _settings(catcher.port, notify_new_users=False, notify_problems=False))
    collector = mail_alerts.ProblemCollector()
    for turned_on in (False, True):
        if turned_on:
            await _save(database, _settings(catcher.port))
        else:
            collector.add("Old")
            mail_alerts._new_users.append("Ada")
        await mail_alerts.send_waiting(collector)
    assert catcher.emails == []


@pytest.mark.asyncio
async def test_the_running_server_reports_an_error(database, catcher, monkeypatch) -> None:
    await _save(database, _settings(catcher.port))
    monkeypatch.setattr(mail_alerts, "CHECK_SECONDS", 0.01)
    monkeypatch.setattr(mail_alerts, "PROBLEM_EMAIL_INTERVAL", mail_alerts.PROBLEM_EMAIL_INTERVAL * 0)

    async with mail_alerts.mail_alerts_lifespan():
        await asyncio.sleep(0.05)
        get_logger("juena.appears_later")  # listened to from the next round on
        await asyncio.sleep(0.05)
        logging.getLogger("juena.appears_later").error("Broken")
        while not catcher.emails:
            await asyncio.sleep(0.01)
    assert "juena.appears_later: Broken" in catcher.emails[0][0].get_content()


@pytest.mark.asyncio
async def test_a_server_that_cannot_start_says_so(database, catcher, monkeypatch) -> None:
    """The whole application, which cannot read IFFLogin's metadata."""
    await _save(database, _settings(catcher.port))
    monkeypatch.setattr(global_config, "SAML_IDP_METADATA_URL", f"http://localhost:{_free_port()}/idp.xml")

    with pytest.raises(Exception) as error:
        async with service.app.router.lifespan_context(service.app):
            pass

    (message, _), = catcher.emails
    assert message["Subject"].startswith("JüNA has ")
    assert f"JüNA could not start ({error.type.__name__})" in message.get_content()
