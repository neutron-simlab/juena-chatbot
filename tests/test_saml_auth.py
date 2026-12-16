from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from fastapi import HTTPException

from juena.server.auth import endpoints as auth_endpoints
from juena_core.log import SECURITY_LOGGER, get_logger
from juena.server.auth.saml import (
    PERSISTENT_NAME_ID_FORMAT,
    SamlAuthenticationError,
    SamlIdentity,
    SamlService,
)
from juena_core.server.database.connection import get_db_session


ROOT = Path(__file__).resolve().parents[1]
#: A browser request as the gateway reports it, for calling ``/auth/acs`` directly.
_REQUEST = SimpleNamespace(client=SimpleNamespace(host="203.0.113.5"))


class _Response:
    in_response_to = "request-1"

    def __init__(self, *, name_id_format: str = PERSISTENT_NAME_ID_FORMAT) -> None:
        self.name_id_format = name_id_format

    def session_info(self) -> dict:
        return {
            "name_id": SimpleNamespace(text="persistent-subject", format=self.name_id_format),
            "issuer": "https://ifflogin.fz-juelich.de/saml/idp.xml",
            "ava": {"mail": ["person@example.org"], "displayName": ["Test Person"]},
        }


def _service_with_client(client) -> SamlService:  # noqa: ANN001
    service = object.__new__(SamlService)
    service.client = client
    service.config = object()
    return service


def test_compose_forwards_the_auth_bypass_override_to_the_container() -> None:
    """A one-shot ``AUTH_DEV_BYPASS=false ./juena up`` must beat the mounted dotenv.

    Without this Compose entry, that command changes only the launcher's
    environment. The application container still reads the
    value from ``/app/.env``, so the documented SAML gate can unknowingly run
    with the development bypass enabled.
    """

    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    assert "AUTH_DEV_BYPASS=${AUTH_DEV_BYPASS:-false}" in compose


def test_saml_response_requires_persistent_name_id() -> None:
    client = SimpleNamespace(
        parse_authn_request_response=lambda *args, **kwargs: _Response()
    )
    identity = _service_with_client(client).parse_response("encoded", {"request-1": "/"})

    assert identity.subject == "persistent-subject"
    assert identity.subject_format == PERSISTENT_NAME_ID_FORMAT
    assert identity.in_response_to == "request-1"
    assert identity.email == "person@example.org"

    client.parse_authn_request_response = lambda *args, **kwargs: _Response(
        name_id_format="urn:oasis:names:tc:SAML:2.0:nameid-format:transient"
    )
    with pytest.raises(SamlAuthenticationError, match="persistent NameID"):
        _service_with_client(client).parse_response("encoded", {"request-1": "/"})


def test_saml_validation_errors_are_rejected_without_leaking_details() -> None:
    def invalid_signature(*args, **kwargs):  # noqa: ANN002, ANN003
        raise ValueError("detailed xml signature failure")

    service = _service_with_client(
        SimpleNamespace(parse_authn_request_response=invalid_signature)
    )
    with pytest.raises(SamlAuthenticationError, match="validation failed") as exc:
        service.parse_response("tampered", {"request-1": "/"})
    assert "detailed" not in str(exc.value)


def test_saml_missing_validation_result_is_rejected() -> None:
    service = _service_with_client(
        SimpleNamespace(parse_authn_request_response=lambda *args, **kwargs: None)
    )
    with pytest.raises(SamlAuthenticationError, match="not authenticated"):
        service.parse_response("invalid", {"request-1": "/"})


@pytest.mark.parametrize(
    "candidate",
    [
        "https://attacker.example/steal",
        "javascript:alert(1)",
        "http://localhost:9501.attacker.example/",
    ],
)
def test_relay_state_rejects_external_destinations(candidate: str) -> None:
    with pytest.raises(HTTPException, match="Unsafe"):
        auth_endpoints._safe_return_url(candidate)


class _Scalars:
    def __init__(self, records: list) -> None:
        self.records = records

    def scalars(self):
        return iter(record for record in self.records if record.consumed_at is None)

    def scalar_one_or_none(self):
        return next(
            (record for record in self.records if record.consumed_at is None),
            None,
        )


class _Session:
    def __init__(self, records: list) -> None:
        self.records = records

    async def execute(self, statement):  # noqa: ANN001
        return _Scalars(self.records)

    def add(self, record) -> None:  # noqa: ANN001
        self.records.append(record)

    async def commit(self) -> None:
        return None


@pytest.mark.asyncio
async def test_acs_consumes_request_once_and_sets_hardened_cookie(
    monkeypatch: pytest.MonkeyPatch, log_output,
) -> None:
    record = SimpleNamespace(
        request_id="request-1",
        relay_state="http://localhost:9501/",
        consumed_at=None,
    )
    session = _Session([record])
    identity = SamlIdentity(
        subject="subject",
        subject_format=PERSISTENT_NAME_ID_FORMAT,
        issuer="https://ifflogin.fz-juelich.de/saml/idp.xml",
        in_response_to="request-1",
    )
    service = SimpleNamespace(parse_response=lambda *args, **kwargs: identity)

    async def fake_upsert(*args, **kwargs):  # noqa: ANN002, ANN003
        return SimpleNamespace(id="user-1", email=None), False

    async def fake_session(*args, **kwargs):  # noqa: ANN002, ANN003
        return "opaque-token"

    monkeypatch.setattr(auth_endpoints, "get_saml_service", lambda: service)
    monkeypatch.setattr(auth_endpoints, "upsert_saml_user_with_creation", fake_upsert)
    monkeypatch.setattr(auth_endpoints, "create_auth_session", fake_session)
    monkeypatch.setattr(auth_endpoints.global_config, "SESSION_COOKIE_SECURE", True)
    security_log = log_output(get_logger(SECURITY_LOGGER))

    response = await auth_endpoints.assertion_consumer_service(
        request=_REQUEST,
        saml_response="signed-response",
        relay_state="http://localhost:9501/",
        login_cookie="request-1",
        session=session,  # type: ignore[arg-type]
    )

    cookie = response.headers["set-cookie"]
    assert "juena_session=opaque-token" in cookie
    assert "HttpOnly" in cookie
    assert "Secure" in cookie
    assert "SameSite=lax" in cookie
    assert "Max-Age=28800" in cookie
    assert record.consumed_at is not None

    with pytest.raises(HTTPException) as replay:
        await auth_endpoints.assertion_consumer_service(
            request=_REQUEST,
            saml_response="signed-response",
            relay_state="http://localhost:9501/",
            login_cookie="request-1",
            session=session,  # type: ignore[arg-type]
        )
    assert replay.value.status_code == 401
    success, refusal = security_log.getvalue().splitlines()
    assert "INFO - login.success user_id=user-1 ip=203.0.113.5" in success
    assert "user.created" not in security_log.getvalue()
    assert "WARNING - login.failed reason=unknown_or_replayed ip=203.0.113.5" in refusal


# ---------------------------------------------------------------------------
# A sign-in belongs to the browser that started it
#
# IFFLogin's signed answer travels through the browser, so whoever signs in can
# copy their own answer before it is delivered. Without a tie to the browser, a
# colleague could make *your* browser deliver *their* answer: you would be
# signed in to their account without noticing, and the key you save and the
# files you upload would land there.
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def sign_in(monkeypatch):
    """The real app with a stand-in for IFFLogin and for Postgres.

    `browser()` opens a separate browser, each with its own cookie jar, so a
    cookie only reaches `/auth/acs` if `/auth/login` really set it there.
    """

    from juena.server.service import app

    session = _Session([])
    request_ids = iter(["request-1", "request-2"])
    answered = {"request_id": "request-1"}

    def answer_for(*args, **kwargs):  # noqa: ANN002, ANN003
        return SamlIdentity(
            subject="subject",
            subject_format=PERSISTENT_NAME_ID_FORMAT,
            issuer="https://ifflogin.fz-juelich.de/saml/idp.xml",
            in_response_to=answered["request_id"],
        )

    service = SimpleNamespace(
        prepare_login=lambda relay_state: (next(request_ids), "https://idp.example/sso?SAMLRequest=signed"),
        parse_response=answer_for,
    )
    first_sign_in = {"created": False}

    async def fake_upsert(*args, **kwargs):  # noqa: ANN002, ANN003
        return SimpleNamespace(id="user-1", email="ada@example.org", display_name="Ada"), first_sign_in["created"]

    async def fake_session(*args, **kwargs):  # noqa: ANN002, ANN003
        return "opaque-token"

    monkeypatch.setattr(auth_endpoints, "get_saml_service", lambda: service)
    monkeypatch.setattr(auth_endpoints, "upsert_saml_user_with_creation", fake_upsert)
    monkeypatch.setattr(auth_endpoints, "create_auth_session", fake_session)
    monkeypatch.setattr(auth_endpoints.global_config, "AUTH_DEV_BYPASS", False)
    monkeypatch.setitem(app.dependency_overrides, get_db_session, lambda: session)

    def browser() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://sp.example")

    # What the browser sends when IFFLogin's page posts the answer back: the
    # form fields, labelled with IFFLogin's origin rather than JüNA's.
    answer = {
        "data": {
            "SAMLResponse": "signed-response",
            "RelayState": auth_endpoints.global_config.UI_PUBLIC_URL.rstrip("/"),
        },
        "headers": {"Origin": "https://ifflogin.fz-juelich.de"},
    }
    yield SimpleNamespace(
        browser=browser, answer=answer, answered=answered, records=session.records,
        service=service, session=session, first_sign_in=first_sign_in,
    )


@pytest.mark.asyncio
async def test_login_gives_the_browser_a_hardened_sign_in_cookie(sign_in) -> None:
    async with sign_in.browser() as browser:
        response = await browser.get("/auth/login")

    assert response.status_code == 303
    assert response.headers["location"].startswith("https://idp.example/sso")
    cookie = response.headers["set-cookie"]
    # `__Host-` makes the browser refuse this cookie from any other host,
    # including a neighbouring one under the same parent domain.
    assert "__Host-juena_login=request-1" in cookie
    assert "HttpOnly" in cookie
    assert "Secure" in cookie
    assert "Path=/" in cookie
    # IFFLogin posts the answer from its own site; `lax` would withhold the cookie.
    assert "SameSite=none" in cookie
    assert "Max-Age=600" in cookie


@pytest.mark.asyncio
async def test_the_browser_that_started_a_sign_in_can_finish_it(sign_in) -> None:
    async with sign_in.browser() as browser:
        await browser.get("/auth/login")
        response = await browser.post("/auth/acs", **sign_in.answer)

    assert response.status_code == 303
    cookies = response.headers.get_list("set-cookie")
    assert any(cookie.startswith("juena_session=opaque-token") for cookie in cookies)
    # The sign-in cookie has done its job and is cleared.
    assert any(cookie.startswith("__Host-juena_login=") and "Max-Age=0" in cookie for cookie in cookies)
    assert sign_in.records[0].consumed_at is not None


@pytest.mark.asyncio
async def test_another_browser_cannot_finish_someone_elses_sign_in(sign_in) -> None:
    """The planted sign-in: a valid answer, delivered by a browser that never asked."""

    async with sign_in.browser() as attacker, sign_in.browser() as victim:
        await attacker.get("/auth/login")
        response = await victim.post("/auth/acs", **sign_in.answer)

    assert response.status_code == 401
    assert "juena_session" not in response.headers.get("set-cookie", "")
    assert sign_in.records[0].consumed_at is None


@pytest.mark.asyncio
async def test_a_browser_mid_sign_in_cannot_be_handed_another_answer(sign_in) -> None:
    """The victim has a sign-in of their own open; the attacker's answer still fails."""

    async with sign_in.browser() as attacker, sign_in.browser() as victim:
        await attacker.get("/auth/login")   # request-1, the one IFFLogin answered
        await victim.get("/auth/login")     # request-2, still waiting
        response = await victim.post("/auth/acs", **sign_in.answer)

    assert response.status_code == 401
    assert "juena_session" not in response.headers.get("set-cookie", "")
    assert all(record.consumed_at is None for record in sign_in.records)


# ---------------------------------------------------------------------------
# What a sign-in leaves in the security log
#
# Administrators find sign-ins, first sign-ins and refusals here. A refusal is
# named by a fixed reason, never by the library's text, which can quote the
# assertion; a sign-in is logged only once it has been saved.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_first_sign_in_names_the_new_user_and_its_request(sign_in, log_output) -> None:
    sign_in.first_sign_in["created"] = True
    security_log = log_output(get_logger(SECURITY_LOGGER))

    async with sign_in.browser() as browser:
        await browser.get("/auth/login")
        response = await browser.post("/auth/acs", **sign_in.answer)

    created, success = security_log.getvalue().splitlines()
    assert "INFO - user.created user_id=user-1 email=ada@example.org" in created
    assert "INFO - login.success user_id=user-1 ip=127.0.0.1" in success
    assert success.endswith(f"[req={response.headers['x-request-id']} user=user-1]")


@pytest.mark.asyncio
async def test_a_sign_in_from_another_browser_is_logged_as_refused(sign_in, log_output) -> None:
    security_log = log_output(get_logger(SECURITY_LOGGER))

    async with sign_in.browser() as attacker, sign_in.browser() as victim:
        await attacker.get("/auth/login")
        await victim.post("/auth/acs", **sign_in.answer)

    lines = security_log.getvalue().splitlines()
    assert len(lines) == 1
    assert "WARNING - login.failed reason=wrong_browser ip=127.0.0.1" in lines[0]


@pytest.mark.asyncio
async def test_an_invalid_response_is_logged_by_reason_not_by_its_contents(
    sign_in, log_output
) -> None:
    def refuse(*args, **kwargs):
        try:
            raise ValueError("<saml:Assertion><saml:NameID>SENTINEL-NAMEID</saml:NameID> Ada Lovelace")
        except ValueError as exc:
            raise SamlAuthenticationError("SAML response validation failed") from exc

    sign_in.service.parse_response = refuse
    security_log = log_output(get_logger(SECURITY_LOGGER))
    everything_else = log_output(logging.getLogger(), auth_endpoints.logger)

    async with sign_in.browser() as browser:
        await browser.get("/auth/login")
        response = await browser.post("/auth/acs", **sign_in.answer)

    assert response.status_code == 401
    lines = security_log.getvalue().splitlines()
    assert len(lines) == 1
    assert "WARNING - login.failed reason=invalid_response ip=127.0.0.1" in lines[0]
    for text in (security_log.getvalue(), everything_else.getvalue()):
        assert "SENTINEL-NAMEID" not in text
        assert "Ada Lovelace" not in text


@pytest.mark.asyncio
async def test_a_sign_in_that_fails_to_save_is_not_logged_as_one(sign_in, log_output) -> None:
    async def lost_connection() -> None:
        raise RuntimeError("the database went away")

    sign_in.first_sign_in["created"] = True
    security_log = log_output(get_logger(SECURITY_LOGGER))

    async with sign_in.browser() as browser:
        await browser.get("/auth/login")
        sign_in.session.commit = lost_connection
        response = await browser.post("/auth/acs", **sign_in.answer)

    assert response.status_code == 500
    assert security_log.getvalue() == ""


@pytest.mark.asyncio
async def test_a_logout_the_idp_starts_logs_how_many_sessions_ended(
    monkeypatch, log_output
) -> None:
    class _Session:
        async def commit(self) -> None:
            return None

    async def fake_revoke(session, subject: str) -> int:
        return 2

    service = SimpleNamespace(parse_logout_request=lambda *args, **kwargs: ("subject-1", None))
    monkeypatch.setattr(auth_endpoints.global_config, "AUTH_DEV_BYPASS", False)
    monkeypatch.setattr(auth_endpoints, "get_saml_service", lambda: service)
    monkeypatch.setattr(auth_endpoints, "revoke_sessions_for_subject", fake_revoke)
    security_log = log_output(get_logger(SECURITY_LOGGER))

    await auth_endpoints.single_logout_service(
        request=SimpleNamespace(method="GET", query_params={"SAMLRequest": "signed"}),
        session=_Session(),
    )

    assert "INFO - logout.idp revoked=2" in security_log.getvalue()
    assert "subject-1" not in security_log.getvalue()


# ---------------------------------------------------------------------------
# Development authentication bypass
# ---------------------------------------------------------------------------


def _reload_config(monkeypatch, **env: str):
    """Re-import the config module with the given environment."""

    import importlib

    import juena.core.config as config_module

    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return importlib.reload(config_module)


def test_dev_bypass_is_refused_outside_development(monkeypatch) -> None:
    """Production must fail to start rather than expose an unauthenticated login."""

    with pytest.raises(RuntimeError, match="AUTH_DEV_BYPASS cannot be enabled"):
        _reload_config(monkeypatch, ENVIRONMENT="production", AUTH_DEV_BYPASS="true")

    # Leave the imported module in its normal development state for other tests.
    _reload_config(monkeypatch, ENVIRONMENT="development", AUTH_DEV_BYPASS="false")


def test_dev_bypass_defaults_to_off(monkeypatch, tmp_path) -> None:
    """Unset means off. Point at an empty dotenv so the developer's own
    .env - which may legitimately enable the bypass - cannot affect this."""

    empty_env = tmp_path / "empty.env"
    empty_env.write_text("")
    monkeypatch.delenv("AUTH_DEV_BYPASS", raising=False)
    config_module = _reload_config(
        monkeypatch,
        JUENA_ENV_PATH=str(empty_env),
        ENVIRONMENT="development",
    )

    assert config_module.global_config.AUTH_DEV_BYPASS is False


@pytest.mark.parametrize("value", ["false", "0", "yes", "on", "", "TRUE-ish"])
def test_dev_bypass_only_accepts_the_exact_string_true(monkeypatch, tmp_path, value) -> None:
    """A near-miss value must fail closed, not accidentally enable the bypass."""

    empty_env = tmp_path / "empty.env"
    empty_env.write_text("")
    config_module = _reload_config(
        monkeypatch,
        JUENA_ENV_PATH=str(empty_env),
        ENVIRONMENT="development",
        AUTH_DEV_BYPASS=value,
    )

    assert config_module.global_config.AUTH_DEV_BYPASS is False


@pytest.mark.asyncio
async def test_dev_login_returns_404_when_bypass_is_disabled(monkeypatch) -> None:
    monkeypatch.setattr(auth_endpoints.global_config, "AUTH_DEV_BYPASS", False)

    with pytest.raises(HTTPException) as exc:
        await auth_endpoints.dev_login(return_to=None, session=object())

    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_saml_login_is_unavailable_while_bypass_is_active(monkeypatch) -> None:
    monkeypatch.setattr(auth_endpoints.global_config, "AUTH_DEV_BYPASS", True)

    with pytest.raises(HTTPException) as exc:
        await auth_endpoints.login(return_to=None, session=object())

    assert exc.value.status_code == 503
    assert "dev-login" in exc.value.detail


@pytest.mark.asyncio
async def test_dev_login_issues_a_real_session_cookie(monkeypatch, log_output) -> None:
    """The bypass exercises the production session path, only skipping the IdP."""

    captured: dict = {}

    class _Session:
        async def commit(self) -> None:
            captured["committed"] = True

    async def fake_upsert(session, identity):  # noqa: ANN001
        captured["identity"] = identity
        return SimpleNamespace(id="user-uuid", email="dev@localhost"), False

    async def fake_create_session(session, user):  # noqa: ANN001
        captured["user"] = user
        return "opaque-dev-token"

    monkeypatch.setattr(auth_endpoints.global_config, "AUTH_DEV_BYPASS", True)
    monkeypatch.setattr(auth_endpoints, "upsert_saml_user_with_creation", fake_upsert)
    monkeypatch.setattr(auth_endpoints, "create_auth_session", fake_create_session)
    security_log = log_output(get_logger(SECURITY_LOGGER))

    response = await auth_endpoints.dev_login(return_to=None, session=_Session())

    assert response.status_code == 303
    assert captured["committed"] is True
    assert captured["identity"].subject == auth_endpoints.DEV_BYPASS_SUBJECT
    assert captured["identity"].issuer == auth_endpoints.DEV_BYPASS_IDP_ENTITY_ID
    # A persistent identity, so the dev user is stable across restarts.
    assert captured["identity"].subject_format == PERSISTENT_NAME_ID_FORMAT

    cookie = response.headers["set-cookie"]
    assert "juena_session=opaque-dev-token" in cookie
    assert "HttpOnly" in cookie
    # Visible in production logs at any level: it must never appear there.
    assert "WARNING - login.dev_bypass user_id=user-uuid" in security_log.getvalue()


@pytest.mark.asyncio
async def test_logout_without_idp_redirect_returns_browser_to_ui(monkeypatch, log_output) -> None:
    captured: dict = {}

    class _Session:
        async def commit(self) -> None:
            captured["committed"] = True

    class _SamlService:
        def prepare_logout(self, subject: str) -> None:
            captured["subject"] = subject
            return None

    async def fake_revoke(session, token: str) -> None:  # noqa: ANN001
        captured["session"] = session
        captured["token"] = token

    session = _Session()
    monkeypatch.setattr(auth_endpoints, "revoke_auth_session", fake_revoke)
    monkeypatch.setattr(auth_endpoints, "get_saml_service", lambda: _SamlService())
    monkeypatch.setattr(
        auth_endpoints.global_config,
        "UI_PUBLIC_URL",
        "http://localhost:9501",
    )

    security_log = log_output(get_logger(SECURITY_LOGGER))
    response = await auth_endpoints.logout(
        request=SimpleNamespace(cookies={"juena_session": "opaque-token"}),
        user=SimpleNamespace(subject="subject-1", id="user-1"),
        session=session,
    )

    assert response.status_code == 303
    assert response.headers["location"] == "http://localhost:9501"
    assert captured == {
        "session": session,
        "token": "opaque-token",
        "committed": True,
        "subject": "subject-1",
    }
    cookie = response.headers["set-cookie"]
    assert "juena_session=" in cookie
    assert "Max-Age=0" in cookie
    assert "INFO - logout.local user_id=user-1" in security_log.getvalue()


@pytest.mark.asyncio
async def test_sp_metadata_is_unavailable_while_bypass_is_active(monkeypatch) -> None:
    """503, not 500.

    `/auth/metadata` is the document handed to the IdP administrator, so the
    first thing anyone tries. Under the bypass there is no SP to describe, and
    an opaque 500 reads like a crash rather than a configuration choice.
    """

    monkeypatch.setattr(auth_endpoints.global_config, "AUTH_DEV_BYPASS", True)

    with pytest.raises(HTTPException) as exc:
        await auth_endpoints.service_provider_metadata()

    assert exc.value.status_code == 503
    assert "AUTH_DEV_BYPASS" in exc.value.detail


@pytest.mark.asyncio
async def test_single_logout_is_unavailable_while_bypass_is_active(monkeypatch) -> None:
    monkeypatch.setattr(auth_endpoints.global_config, "AUTH_DEV_BYPASS", True)

    request = SimpleNamespace(method="GET", query_params={"SAMLRequest": "ignored"})

    with pytest.raises(HTTPException) as exc:
        await auth_endpoints.single_logout_service(request=request, session=object())

    assert exc.value.status_code == 503


def test_the_app_starts_with_pysaml2_silenced_on_all_of_stderr() -> None:
    """The real startup in a fresh process, read on everything it writes.

    PySAML2 logs the NameID at INFO and the assertion when verification
    fails; prose like that can name a person even after redaction.
    """

    import os
    import subprocess
    import sys

    script = """
import logging, sys
import juena.server.service
print("started", file=sys.stderr, flush=True)
for name in ("saml2", "saml2.response", "saml2.client_base", "saml2.sigver"):
    for level in (logging.INFO, logging.WARNING, logging.ERROR):
        logging.getLogger(name).log(level, "<saml:NameID>SENTINEL-NAMEID</saml:NameID> for Ada Lovelace")
logging.getLogger("somelibrary").warning("visible library warning")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=ROOT, env=os.environ.copy(),
        capture_output=True, text=True, timeout=300, check=False,
    )

    assert result.returncode == 0, result.stderr[-3000:]
    assert "SENTINEL-NAMEID" not in result.stderr
    assert "Ada Lovelace" not in result.stderr
    after_startup = result.stderr.split("started\n", 1)[1].splitlines()
    assert len(after_startup) == 1, after_startup
    assert "somelibrary - WARNING - visible library warning [req=- user=-]" in after_startup[0]
