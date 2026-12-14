"""Everything the API and UI processes write to the console, read in a fresh process."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(script: str, *args: str) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [sys.executable, "-c", script, str(ROOT), *args], cwd=ROOT, env=os.environ.copy(),
        capture_output=True, text=True, timeout=300, check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result


_ACCESS = """
import asyncio, socket, sys

import httpx, uvicorn

import juena.server.service


async def app(scope, receive, send):
    if scope["type"] == "http":
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})


async def main():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    # As main.py starts it: uvicorn writes through the app's logging.
    server = uvicorn.Server(uvicorn.Config(app, log_level="info", log_config=None))
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.05)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:%d" % sock.getsockname()[1]) as client:
        await client.get("/threads/2b0c/files/download", params={"path": "SENTINEL-Ada-Lovelace-beamtime.pdf"})
        await client.get("/auth/sls", params={"SAMLRequest": "SENTINEL-SAML-MESSAGE", "RelayState": "x"})
    server.should_exit = True
    await serving


asyncio.run(main())
"""


def test_api_access_lines_keep_the_path_but_not_the_query() -> None:
    """A file read names the file in ``?path=``; IFFLogin's logout carries SAML."""

    result = _run(_ACCESS)

    assert '"GET /threads/2b0c/files/download HTTP/1.1" 200' in result.stderr
    assert '"GET /auth/sls HTTP/1.1" 200' in result.stderr
    assert "SENTINEL" not in result.stdout + result.stderr
    assert "Ada-Lovelace" not in result.stdout + result.stderr


_PROFILE_FAILURE = """
import sys
sys.path.insert(0, sys.argv[1])
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from juena.core.config import global_config

if sys.argv[2] == "configured":
    global_config.ENVIRONMENT = "production"
    from app.console_logging import configure_console_logging
    configure_console_logging()


test = AppTest.from_string("from app.profile_page import render_profile_page\\nrender_profile_page()\\n")
test.session_state.user = {
    "id": "alice", "display_name": None, "email": None, "chat_ready": False,
    "credentials": {service: {"saved": False, "available": False, "validated_at": None,
                              "endpoint": "https://%s.invalid" % service}
                    for service in ("blablador", "tavily", "context7")},
}
client = Mock()
client.save_api_key.side_effect = RuntimeError("provider echoed SENTINEL-PERSONAL-KEY for Ada Lovelace")
test.session_state.client = client
test.run()
test.text_input[0].set_value("SENTINEL-PERSONAL-KEY")
test.button[0].click().run()
assert test.exception, "the failure must reach Streamlit's own handler"
"""


def test_a_failed_key_save_in_the_ui_is_logged_without_its_message() -> None:
    """Both stdout and stderr reach the journal.

    Unconfigured, Streamlit prints the exception with Rich to stdout, message
    included.
    """

    unconfigured = _run(_PROFILE_FAILURE, "plain")
    assert "SENTINEL-PERSONAL-KEY" in unconfigured.stdout + unconfigured.stderr, \
        "the check must see what Streamlit prints"

    result = _run(_PROFILE_FAILURE, "configured")
    console = result.stdout + result.stderr

    assert "SENTINEL-PERSONAL-KEY" not in console
    assert "Ada Lovelace" not in console
    assert "streamlit.error_util - ERROR - Uncaught app execution [req=- user=-]" in result.stderr
    assert "RuntimeError" in result.stderr
