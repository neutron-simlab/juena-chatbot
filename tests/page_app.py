"""The real JüNA server for the React page's browser tests, without Blablador.

Everything runs as in production: sign-in, database, agent, streaming, stop,
uploads and the page itself. Two things are replaced. A small local program
answers in Blablador's place, so a test knows every answer in advance. It also
plays Blablador's key service, approval page included, and checks Tavily keys.
And the agent gets two extra tools, one that only waits and one that delivers a
plot, because running real code needs the sandbox. Email goes to a local mail
server, which shows what it received at ``http://127.0.0.1:19625/emails``.
Langfuse is on, played by the same local program; what reached it is at
``http://127.0.0.1:19625/langfuse-requests``.

Start it with ``./juena page-test`` (or ``./juena page-test --serve`` to try the
page by hand). A word in square brackets chooses the answer: ``[formulas]``,
``[wait 5]``, ``[ask]``, ``[plot]``, ``[delegate]``, ``[specialists]``, ``[memory]``, ``[files]``, ``[fail]``.
A conversation with the word ``[topic]`` gets a name, the others have no topic yet.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import secrets
import tempfile
import threading
from pathlib import Path

from juena_core.schema.llm_models import BlabladorModelName

PORT = int(os.getenv("PAGE_TEST_PORT", "19624"))
MODEL_PORT = PORT + 1
MAIL_PORT = PORT + 3
FILES = Path(tempfile.mkdtemp(prefix="juena-page-test-"))
os.environ.update({
    "ENVIRONMENT": "development",
    "AUTH_DEV_BYPASS": "true",
    "DATABASE_URL": os.environ["JUENA_TEST_DATABASE_URL"],
    "JUENA_SECRET_KEY": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
    "JUENA_PUBLIC_URL": f"http://localhost:{PORT}",
    "UI_PUBLIC_URL": "http://localhost:19626",
    "SERVER_HOST": "127.0.0.1",
    "SANDBOX_ENABLED": "false",
    "SANDBOX_ARTIFACT_ROOT": str(FILES / "artifacts"),
    "SANDBOX_AUDIT_FILE": str(FILES / "audit.jsonl"),
    "SANDBOX_WORKSPACE_ROOT": str(FILES / "workspaces"),
    "SANDBOX_IDENTITY_SECRET": "juena-test-filesystem-identity-secret",
    "LANGSMITH_TRACING": "false",
    # Only users who include their chats in the evaluations are traced, so the
    # other tests send nothing; Langfuse is played by the stand-in below.
    "LANGFUSE_TRACING": "true",
    "LANGFUSE_BASE_URL": f"http://127.0.0.1:{MODEL_PORT}",
    "LANGFUSE_PUBLIC_KEY": "pk-lf-page-test",
    "LANGFUSE_SECRET_KEY": "sk-lf-page-test",
    "LANGFUSE_PSEUDONYM_KEY": "page-test-pseudonym-key-of-32-characters",
    "LANGFUSE_FLUSH_INTERVAL": "1",
    # Unlike the usual default, this model has no limit of requests per second.
    "BLABLADOR_DEFAULT_MODEL": BlabladorModelName.GPT_OSS.value,
    "MAX_RETRIES": "0",
})

import uvicorn  # noqa: E402
from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse  # noqa: E402
from langchain.tools import ToolRuntime  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import juena_core.config  # noqa: E402
from juena.agents import juena_agent  # noqa: E402
from juena.core.config import Config, _configure_core  # noqa: E402
from juena.server import blablador_connect, credentials  # noqa: E402
from juena.server.chat_names import NAMING_MODEL  # noqa: E402
from juena_core.agents.specialist_outcome import _identity  # noqa: E402
from juena_core.artifacts import get_artifact_store  # noqa: E402
from mail_catcher import MailCatcher  # noqa: E402

FORMULAS = (Path(__file__).parent / "page_answer.md").read_text(encoding="utf-8")
blablador = FastAPI()


@blablador.get("/models")
async def models() -> dict:
    """Accept every key."""
    return {"object": "list", "data": []}


def _call(name: str, **arguments) -> dict:
    return {"name": name, "arguments": json.dumps(arguments)}


async def _reply(messages: list[dict]) -> str | list[dict]:
    """Decide what the model says next: a text, or the tools it wants to use."""
    texts = [(index, str(message["content"])) for index, message in enumerate(messages) if message["role"] == "user"]
    asked = next(((index, text) for index, text in reversed(texts) if re.search(r"\[\w+( \d+)?\]", text)), texts[-1])
    results = [str(message["content"]) for message in messages[asked[0]:] if message["role"] == "tool"]
    guidance = [text for index, text in texts if index > asked[0]]
    word, seconds = re.search(r"\[(\w+)(?: (\d+))?\]|$", asked[1]).groups()
    if word == "formulas":
        return FORMULAS
    if word == "files":
        return "I can read: " + ", ".join(sorted(set(re.findall(r"/workspace/uploads/[\w.-]+", asked[1]))))
    if not results:
        calls = {
            "wait": [_call("wait", seconds=int(seconds or 5))],
            "ask": [_call("ask_user", question="Which model, $P(q)$ of a sphere or of a cylinder?", options=["Sphere", "Cylinder"])],
            "plot": [_call("deliver_plot")],
            "delegate": [_call("task", subagent_type="software-specialist", description="Find the sphere model. [report]")],
            "memory": [_call("task", subagent_type="neutron-research-specialist", description="Up or down? [unsourced]")],
            # Both at once; each lists a folder, then thinks for a while before it reports.
            "specialists": [
                _call("task", subagent_type="neutron-research-specialist", description="Find the paper. [list 10]"),
                _call("task", subagent_type="software-specialist", description="Find the code. [list 10]"),
            ],
            "list": [_call("ls", path="/")],
            "unsourced": [_call("SpecialistReport", status="completed", finding="Down, from memory.")],
        }.get(word)
        if calls:
            return calls
    if word == "list":
        await asyncio.sleep(int(seconds))
        return [_call("SpecialistReport", status="completed", finding="Listed the folder.")]
    if guidance:
        return f"Done, and I followed your guidance: {guidance[-1]}"
    if word == "ask":
        return f"Then I use this: {results[-1]}"
    if word == "plot":
        return "Here is the fitted curve."
    return f"You asked: {asked[1][:200]}" if not results else "Done."


@blablador.post("/chat/completions")
async def complete(request: Request):
    """Answer one request of the agent, word by word when it asks for that."""
    body = await request.json()
    if any("[fail]" in str(message["content"]) for message in body["messages"][-1:]):
        return JSONResponse({"error": {"message": "Key refused", "type": "auth"}}, status_code=401)
    if body["model"] == NAMING_MODEL:
        reply = "Size of micelles" if "[topic]" in body["messages"][-1]["content"] else "NONE"
    else:
        reply = await _reply(body["messages"])
    number = len(body["messages"])
    message = {"role": "assistant", "content": reply} if isinstance(reply, str) else {
        "role": "assistant", "content": None,
        # Unique, as Blablador's are: two specialists at the same point must not share one.
        "tool_calls": [{"index": index, "id": f"call-{secrets.token_hex(4)}", "type": "function", "function": call} for index, call in enumerate(reply)],
    }
    frame = {"id": f"answer-{number}", "created": 0, "model": body["model"]}
    if not body.get("stream"):
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        return {**frame, "object": "chat.completion", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": usage}

    async def words():
        deltas = [message] if not isinstance(reply, str) else [{"role": "assistant", "content": word} for word in re.findall(r"\s*\S+\s*", reply)]
        for delta in deltas:
            yield f"data: {json.dumps({**frame, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]})}\n\n"
            await asyncio.sleep(0.005)
        end = {**frame, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        yield f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n"

    return StreamingResponse(words(), media_type="text/event-stream")


# Blablador's key service: the page asks for a key, the user approves it on the
# service's own page, and JüNA collects it. The codes use Blablador's letters.
_approvals: dict[str, dict] = {}


@blablador.post("/api/v1/key-requests")
async def request_key() -> dict:
    """Open a request for a key, as Blablador's service does."""
    code = "-".join("".join(secrets.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(4)) for _ in range(2))
    _approvals[code] = {"request_id": secrets.token_hex(8), "status": "pending"}
    return {"user_code": code, "request_id": _approvals[code]["request_id"], "interval": 1, "expires_in": 600,
            "approve_url": f"http://127.0.0.1:{MODEL_PORT}/key-requests/{code}"}


@blablador.get("/key-requests/{code}", response_class=HTMLResponse)
async def approval_page(code: str) -> str:
    """The page where the user approves or declines."""
    return (f"<!doctype html><title>Blablador</title><h1>JüNA Chatbot asks for a key</h1><p>{code}</p>"
            f'<form method="post" action="{code}/approved"><button>Approve</button></form>'
            f'<form method="post" action="{code}/denied"><button>Decline</button></form>')


@blablador.post("/key-requests/{code}/{decision}", response_class=HTMLResponse)
async def decide(code: str, decision: str) -> str:
    """Record the user's decision."""
    _approvals[code]["status"] = decision
    return "<!doctype html><p>Done. You can close this tab.</p>"


@blablador.post("/api/v1/key-requests/poll")
async def poll_key(request: Request) -> dict:
    """Tell JüNA how the request stands, and hand over the key once approved."""
    request_id = (await request.json())["request_id"]
    status = next(item["status"] for item in _approvals.values() if item["request_id"] == request_id)
    return {"status": status, "token": "page-test-key"} if status == "approved" else {"status": status}


@blablador.get("/usage")
async def tavily_usage(request: Request) -> JSONResponse:
    """Tavily's key check. It refuses one key, so a test can see a refusal."""
    if request.headers["authorization"] == "Bearer refused-key":
        return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    return JSONResponse({"key": {"usage": 0}})


mail_server = MailCatcher(FILES, MAIL_PORT)
_langfuse_requests: list[dict] = []


@blablador.api_route("/api/public/{path:path}", methods=["GET", "POST", "DELETE"])
async def langfuse(path: str, request: Request) -> JSONResponse:
    """Langfuse, as JüNA uses it: traces and scores come in, and turning sharing off searches and deletes."""
    _langfuse_requests.append({"method": request.method, "path": path})
    if path == "v2/observations":
        return JSONResponse({"data": [{"id": "page-test-observation", "traceId": "page-test-trace"}], "meta": {}})
    if path == "ingestion":
        return JSONResponse({"successes": [], "errors": []}, status_code=207)
    return JSONResponse({})


@blablador.get("/langfuse-requests")
async def langfuse_requests() -> list[dict]:
    """Every request that reached Langfuse, so a test can read them."""
    return _langfuse_requests


@blablador.get("/emails")
async def emails() -> list[dict]:
    """Every email JüNA sent, so a test can read them."""
    return [{"to": recipients, "subject": message["Subject"], "from": message["From"], "text": message.get_content()}
            for message, recipients in mail_server.emails]


@tool
async def wait(seconds: int) -> str:
    """Wait, as a long search would."""
    await asyncio.sleep(seconds)
    return "Waited"


@tool
def deliver_plot(runtime: ToolRuntime) -> str:
    """Deliver a plot, its data and the commands, as a finished analysis would."""
    picture = Image.new("RGB", (640, 400), "white")
    ImageDraw.Draw(picture).line([(40, 60), (200, 90), (330, 260), (600, 350)], fill="#c4570f", width=3)
    png = io.BytesIO()
    picture.save(png, "PNG")
    user_id, thread_id = _identity(runtime)
    for filename, content, extra in [
        ("fit.png", png.getvalue(), {"caption": "Fitted curve", "workspace_path": "/workspace/outputs/fit.png"}),
        ("fit.csv", b"q,I\n0.05,812\n", {"workspace_path": "/workspace/outputs/fit.csv"}),
        ("commands.txt", b"python fit.py\n", {"category": "record"}),
    ]:
        get_artifact_store().register_artifact(
            user_id=user_id, thread_id=thread_id, run_id=None, filename=filename, content=content, **extra)
    return "Saved the plot"


def main() -> None:
    """Start the stand-in, point JüNA to it, and serve JüNA until stopped."""
    model = uvicorn.Server(uvicorn.Config(blablador, host="127.0.0.1", port=MODEL_PORT, log_level="warning"))
    threading.Thread(target=model.run, daemon=True).start()
    os.environ["SSL_CERT_FILE"] = str(mail_server.certificate)
    mail_server.start()

    # The settings accept only HTTPS addresses, so the stand-in is put in afterwards.
    Config.BLABLADOR_BASE_URL = f"http://127.0.0.1:{MODEL_PORT}"
    juena_core.config._settings = None
    _configure_core()
    blablador_connect.API_ENDPOINT = blablador_connect._GENERATOR = Config.BLABLADOR_BASE_URL
    blablador_connect._REQUESTS = f"{Config.BLABLADOR_BASE_URL}/api/v1/key-requests"
    addresses = credentials.service_endpoint
    credentials.service_endpoint = lambda service: Config.BLABLADOR_BASE_URL if service == "tavily" else addresses(service)
    research_tools = juena_agent.build_research_tools
    juena_agent.build_research_tools = lambda names: [*research_tools(names), wait, deliver_plot]

    from juena.server.service import app
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_config=None)


if __name__ == "__main__":
    main()
