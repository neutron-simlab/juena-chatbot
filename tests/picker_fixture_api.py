"""Fixture API for the @ picker browser test: core's real filesystem routes over a
temporary workspace. Never uses provider credentials."""
import asyncio
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from juena_core.filesystem import api as routes
from juena_core.filesystem.service import ConversationFilesystem
from juena_core.filesystem.storage import WorkspaceStore
from juena_core.server.chat.repository import ChatNotFoundError
from juena_core.server.database.connection import get_db_session

API = "http://127.0.0.1:19624"
UI = "http://127.0.0.1:19623"
COOKIE = "picker-browser-cookie"
FILES = {
    "one": {"uploads/scan.csv": b"value\n1\n2\n9\n", "uploads/background.csv": b"value\n1\n1\n1\n", "fit.py": b"# fit\n"},
    "two": {"uploads/spectrum.dat": b"0 1\n"},
}


def start_fixture_api():
    temporary = tempfile.TemporaryDirectory(prefix="juena-picker-")
    filesystem = ConversationFilesystem(WorkspaceStore(Path(temporary.name)),
                                        identity_secret="picker-browser-secret-at-least-32-characters")
    api = FastAPI()
    api.add_middleware(CORSMiddleware, allow_origins=[UI], allow_credentials=True,
                       allow_methods=["GET", "PUT"], allow_headers=["Content-Type"])
    # A held request waits until /test/release: "listing" holds folder listings,
    # "selection" holds the revision lookup that choosing a file makes.
    gate: dict = {"held": None, "suffix": None}

    def principal(request: Request):
        if request.cookies.get("juena_session") != COOKIE:
            raise HTTPException(401, "Session expired")
        return SimpleNamespace(id="alice")

    async def owner(session, user_id, thread_id, *, agent_id):
        if user_id != "alice" or thread_id not in FILES:
            raise ChatNotFoundError(thread_id)
        return SimpleNamespace(agent_id="test")

    async def snapshot(config):
        return SimpleNamespace(values={"files": {}})

    async def agent(_agent_id):
        return SimpleNamespace(aget_state=snapshot)

    async def nothing_pending(*args):
        return None

    async def session():
        yield object()

    routes.get_owned_chat = owner
    routes.get_agent = agent
    routes.first_pending_interrupt = nothing_pending
    api.dependency_overrides[get_db_session] = session
    api.include_router(routes.build_filesystem_router(principal, filesystem, browser_origins=(UI,)))
    for thread, files in FILES.items():
        workspace = filesystem.for_thread("alice", thread)
        workspace.ensure()
        for name, content in files.items():
            workspace.store.put(workspace.workspace_id, "/workspace/" + name, content)

    @api.middleware("http")
    async def hold_requests(request, call_next):
        # Lets the test act while the picker's request is still in flight.
        if (held := gate["held"]) is not None and request.url.path.endswith(gate["suffix"]):
            await held.wait()
        return await call_next(request)

    @api.get("/chats/{thread_id}")
    async def chat(thread_id: str, request: Request):
        principal(request)
        if thread_id not in FILES:
            raise HTTPException(404)
        return {"thread_id": thread_id, "agent_id": "test"}

    @api.post("/test/hold/{what}")
    async def hold(what: str):
        gate["suffix"] = {"listing": "/filesystem", "selection": "/filesystem/analysis-file"}[what]
        gate["held"] = asyncio.Event()
        return {"ok": True}

    @api.post("/test/release")
    async def release():
        if gate["held"] is not None:
            gate["held"].set()
        gate["held"] = None
        return {"ok": True}

    server = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=19624, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    assert server.started
    api.state.temporary = temporary
    return API
