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


_ACCESS = r"""
import asyncio, socket, sys

import httpx, uvicorn

import juena.server.service


async def app(scope, receive, send):
    if scope["type"] == "http":
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})
    elif scope["type"] == "websocket":
        # Refused, as an app without that socket does; uvicorn logs the attempt.
        await receive()
        await send({"type": "websocket.close"})


async def handshake(port, target):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(("GET %s HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                  "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n" % target).encode())
    await writer.drain()
    await reader.readline()
    writer.close()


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
    await handshake(sock.getsockname()[1], "/socket?file=SENTINEL-Ada-Lovelace-socket")
    server.should_exit = True
    await serving


asyncio.run(main())
"""


def test_api_access_and_handshake_lines_keep_the_path_but_not_the_query() -> None:
    """A file read names the file in ``?path=``; IFFLogin's logout carries SAML."""

    result = _run(_ACCESS)

    assert '"GET /threads/2b0c/files/download HTTP/1.1" 200' in result.stderr
    assert '"GET /auth/sls HTTP/1.1" 200' in result.stderr
    assert '"WebSocket /socket" 403' in result.stderr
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
next(button for button in test.button if button.label == "Check and save").click().run()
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


_UI_SERVER = """
import socket, subprocess, sys, time, urllib.request

from streamlit.proto.BackMsg_pb2 import BackMsg
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg
from websockets.sync.client import connect

with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
base = "127.0.0.1:%d" % port
server = subprocess.Popen(
    [sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port=%d" % port,
     "--server.address=127.0.0.1", "--server.headless=true"],
    cwd=sys.argv[1], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
try:
    deadline = time.monotonic() + 120
    while True:
        try:
            if urllib.request.urlopen("http://%s/_stcore/health" % base, timeout=1).status == 200:
                break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.2)
    # The first connection after a cold start, before any page has run.
    with connect("ws://%s/_stcore/stream?file=SENTINEL-COLD-START" % base, origin="http://" + base) as ws:
        rerun = BackMsg()
        rerun.rerun_script.query_string = ""
        ws.send(rerun.SerializeToString())
        while True:
            message = ForwardMsg()
            message.ParseFromString(ws.recv(timeout=60))
            if message.WhichOneof("type") == "script_finished":
                break
        # The page has run and installed the UI logging policy.
        with connect("ws://%s/_stcore/stream?file=SENTINEL-AFTER-PAGE" % base, origin="http://" + base):
            pass
finally:
    server.terminate()
    out, err = server.communicate(timeout=30)
sys.stdout.write(out)
sys.stderr.write(err)
"""


def test_ui_handshake_lines_never_carry_the_query() -> None:
    """Streamlit's server logs WebSocket handshakes once the page has run."""

    result = _run(_UI_SERVER)
    console = result.stdout + result.stderr

    assert "SENTINEL" not in console
    assert '"WebSocket /_stcore/stream" [accepted]' in result.stderr, "the check must see a handshake line"
