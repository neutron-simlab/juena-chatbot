"""What leaves the process for Langfuse, read off the wire.

Traces carry the full text of a run, so an administrator can see what a user
saw (src/juena/server/tracing.py). Three things never leave: credentials,
images, and the raw user id. These tests hold that to the bytes. The real
`start_langfuse()` builds the real client and OTLP exporter, aimed at a local
HTTP server that records every request the SDK makes. Chats run through core's
real stream, upload and resume routes with the chatbot's own error mapper; a
research job through the real runner. Each scenario checks that the text an
administrator needs arrived, and that the planted key, image and user id did
not -- span names, attributes, status descriptions, events, links and
resource included.
"""

from __future__ import annotations

import base64
import gzip
import json
import re
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import httpx
import openai
import pytest
from deepagents.middleware.filesystem import FilesystemMiddleware
from fastapi import FastAPI, Request
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langfuse import LangfuseOtelSpanAttributes as A
from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import Link, SpanContext, Status, StatusCode, TraceFlags

import juena_core.tracing as core_tracing
from juena_core.agents.ask_user import build_ask_user_tool
from juena_core.artifacts import ArtifactStore, set_artifact_store_for_tests
from juena_core.server.api import endpoints
from juena_core.server.chat.input_constants import UPLOADS_PREFIX
from juena_core.server.database.connection import get_db_session
from juena_core.server.service import RequestLogContext

import juena.server.tracing as langfuse_tracing
from juena.core.config import Config
from juena.core.personal_models import credential_error_message
from juena.research import runner

OTLP_PATH = "/api/public/otel/v1/traces"
INGESTION_PATH = "/api/public/ingestion"
OWNER = UUID("5f0c2d1e-7a44-4c1b-9e1f-3b2a6d8c9e01")
#: A key as a user might paste it into a chat.
KEY = "sk-juena9f3c2b7d41e8a6"
#: The smallest valid PNG, as a user could paste it into a message.
PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)
#: A figure as a tool hands it to the model: bare base64 in a content block.
FIGURE = base64.b64encode(bytes(range(256)) * 3).decode()
FIGURE_PART = FIGURE[100:164]


class _Recorder(BaseHTTPRequestHandler):
    """Records each request and answers the way Langfuse does."""

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
        self.server.seen.append((self.path, dict(self.headers), body))
        reply = b'{"successes": [], "errors": []}' if self.path == INGESTION_PATH else b""
        self.send_response(207 if self.path == INGESTION_PATH else 200)
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    do_GET = do_PUT = do_POST

    def log_message(self, *args: Any) -> None:
        pass


@dataclass
class _Sent:
    requests: list[tuple[str, dict[str, str], bytes]]
    spans: list[Any]
    scores: list[dict[str, Any]]

    def attributes(self, span: Any) -> dict[str, Any]:
        return {item.key: _value(item.value) for item in span.attributes}


def _value(value: Any) -> Any:
    kind = value.WhichOneof("value")
    return getattr(value, kind) if kind else None


@pytest.fixture
def wire(monkeypatch):
    """Production's `start_langfuse()`, sending to a local recorder.

    Nothing is injected: the client, its OTLP exporter and the tracer provider
    are built exactly as at startup. A unique public key gives this test its
    own SDK resources; the SDK keeps one set per key for the whole process.
    """

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
    server.seen = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(Config, "LANGFUSE_PUBLIC_KEY", f"pk-lf-{uuid4().hex}")
    monkeypatch.setattr(Config, "LANGFUSE_SECRET_KEY", "sk-lf-wire-test")
    monkeypatch.setattr(Config, "LANGFUSE_BASE_URL", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setattr(Config, "LANGFUSE_PSEUDONYM_KEY", "a-pseudonym-key-of-at-least-32-characters")
    monkeypatch.setattr(Config, "JUENA_RELEASE", "release-3f2a9c1")
    monkeypatch.setattr(Config, "ENVIRONMENT", "production")
    # Left on, the SDK would upload pasted images; startup must switch it off.
    monkeypatch.setenv("LANGFUSE_MEDIA_UPLOAD_ENABLED", "true")
    monkeypatch.setattr(core_tracing, "_hook", None)
    monkeypatch.setattr(langfuse_tracing, "_client", None)
    monkeypatch.setattr(langfuse_tracing, "_pseudonym_key", None)

    langfuse_tracing.start_langfuse()
    client = langfuse_tracing._client

    def sent() -> _Sent:
        client.flush()
        spans, scores = [], []
        for path, _headers, body in server.seen:
            if path == OTLP_PATH:
                for resource_spans in ExportTraceServiceRequest.FromString(body).resource_spans:
                    for scope in resource_spans.scope_spans:
                        spans.extend(scope.spans)
            elif path == INGESTION_PATH:
                scores.extend(
                    event["body"] for event in json.loads(body)["batch"]
                    if event["type"] == "score-create"
                )
        return _Sent(list(server.seen), spans, scores)

    yield sent
    client.shutdown()
    server.shutdown()
    server.server_close()


def _assert_clean(
    sent: _Sent, *, present: tuple[str, ...], removed: tuple[str, ...] = (), thread_id: str
) -> None:
    """The text arrived; credentials, images and the raw user id did not."""

    assert sent.spans, "the scenario sent no spans, so it proves nothing"
    traces = b"".join(body for path, _headers, body in sent.requests if path == OTLP_PATH)
    for text in present:
        assert text.encode() in traces, f"{text!r} did not reach Langfuse"
    for secret in (*removed, str(OWNER)):
        for path, headers, body in sent.requests:
            assert secret.encode() not in body, f"{secret!r} was sent to {path}"
            assert secret not in json.dumps(headers)
    for path, _headers, _body in sent.requests:
        assert path in (OTLP_PATH, INGESTION_PATH), f"unexpected request to {path}"
    user = langfuse_tracing.user_pseudonym(str(OWNER))
    for span in sent.spans:
        attributes = sent.attributes(span)
        assert not span.events and not span.links
        assert attributes[A.TRACE_SESSION_ID] == thread_id
        assert attributes[A.TRACE_USER_ID] == user
        assert attributes[A.RELEASE] == "release-3f2a9c1"
        assert attributes[A.ENVIRONMENT] == "production"


def _trace_ids(sent: _Sent) -> set[str]:
    return {span.trace_id.hex() for span in sent.spans}


def _request_ids(sent: _Sent) -> set[str]:
    return {
        value
        for span in sent.spans
        for key, value in sent.attributes(span).items()
        if key.endswith(".juena_request_id")
    }


def _outcomes(sent: _Sent) -> list[tuple[str, str]]:
    return [
        (score["value"], score["metadata"]["operation"])
        for score in sent.scores
        if score["name"] == "outcome"
    ]


class _Scripted(FakeMessagesListChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> _Scripted:
        return self


class _Refused(_Scripted):
    """Blablador refuses, quoting the user's name and the key it was sent."""

    def _refuse(self) -> None:
        upstream = httpx.Response(
            429, request=httpx.Request("POST", "https://api.blablador.fz-juelich.de/v1/chat")
        )
        raise openai.RateLimitError(
            f"Rate limit for Grace-Hopper-2b8e using {KEY}", response=upstream, body=None
        )

    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        self._refuse()

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        self._refuse()


@pytest.fixture
def chat_app(monkeypatch, tmp_path):
    """Core's real chat routes, wired with the chatbot's error mapper."""

    async def ensure(session, user_id, thread_id, agent_id, **kwargs):
        return SimpleNamespace(thread_id=thread_id, updated_at=None)

    async def owned(session, user_id, thread_id, *, agent_id):
        return await ensure(session, user_id, thread_id, agent_id)

    class Session:
        async def commit(self) -> None:
            pass

    async def session():
        yield Session()

    async def principal(request: Request):
        return SimpleNamespace(id=OWNER)

    monkeypatch.setattr(endpoints, "ensure_owned_chat", ensure)
    monkeypatch.setattr(endpoints, "get_owned_chat", owned)
    set_artifact_store_for_tests(ArtifactStore(tmp_path / "artifacts", tmp_path / "audit.jsonl"))

    def build(graph: Any) -> httpx.AsyncClient:
        async def get_agent(*args: Any, **kwargs: Any) -> Any:
            return graph

        monkeypatch.setattr(endpoints, "get_agent", get_agent)
        app = FastAPI()
        app.dependency_overrides[get_db_session] = session
        app.include_router(
            endpoints.build_api_router(
                principal, invocation_error=credential_error_message, run_controls=True
            )
        )
        app.add_middleware(RequestLogContext)
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture")

    yield build
    set_artifact_store_for_tests(None)


@pytest.mark.asyncio
async def test_a_completed_turn_arrives_in_full_without_the_key_in_it(wire, chat_app) -> None:
    thread_id = str(uuid4())
    answer = AIMessage(
        content="Ada-Lovelace-7f3a's notes describe the beam alignment.",
        usage_metadata={"input_tokens": 1234, "output_tokens": 56, "total_tokens": 1290},
    )
    graph = create_agent(_Scripted(responses=[answer]), tools=[], checkpointer=InMemorySaver())
    async with chat_app(graph) as client:
        response = await client.post(
            "/juena/stream",
            json={"thread_id": thread_id, "message": f"Summarise Ada-Lovelace-7f3a's notes. My key is {KEY}"},
        )

    assert "beam alignment" in response.text
    sent = wire()
    _assert_clean(
        sent,
        present=("Summarise Ada-Lovelace-7f3a's notes. My key is sk-[REDACTED]", "beam alignment"),
        removed=(KEY,),
        thread_id=thread_id,
    )
    assert _request_ids(sent) == {response.headers["x-request-id"]}
    assert _outcomes(sent) == [("completed", "stream")]
    [first_answer] = [s for s in sent.scores if s["name"] == "server_first_answer_seconds"]
    assert first_answer["value"] >= 0
    assert {s["traceId"] for s in sent.scores} == _trace_ids(sent)
    usage = [
        json.loads(sent.attributes(span)[A.OBSERVATION_USAGE_DETAILS])
        for span in sent.spans
        if A.OBSERVATION_USAGE_DETAILS in sent.attributes(span)
    ]
    assert {"input": 1234, "output": 56, "total": 1290}.items() <= usage[0].items()


@pytest.mark.asyncio
async def test_a_pasted_image_is_neither_uploaded_nor_sent(wire, chat_app) -> None:
    """The SDK uploads a message that is a base64 data URI as media, unless told not to."""

    thread_id = str(uuid4())
    graph = create_agent(
        _Scripted(responses=[AIMessage(content="A single pixel.")]), tools=[], checkpointer=InMemorySaver()
    )
    async with chat_app(graph) as client:
        response = await client.post(
            "/juena/stream", json={"thread_id": thread_id, "message": f"data:image/png;base64,{PNG}"}
        )

    assert "A single pixel." in response.text
    sent = wire()
    _assert_clean(
        sent, present=("A single pixel.", langfuse_tracing.IMAGE_REMOVED), removed=(PNG,), thread_id=thread_id
    )


@pytest.mark.asyncio
async def test_a_figure_a_tool_returns_is_removed_and_the_rest_kept(wire, chat_app) -> None:
    thread_id = str(uuid4())

    @tool
    def plot_detector(run: str) -> list[dict[str, str]]:
        """Plot a detector run."""
        return [
            {"type": "text", "text": f"Plot of detector run {run}"},
            {"type": "image", "base64": FIGURE, "mime_type": "image/png"},
        ]

    call = AIMessage(
        content="", tool_calls=[{"name": "plot_detector", "args": {"run": "77-b4c2"}, "id": "p1"}]
    )
    graph = create_agent(
        _Scripted(responses=[call, AIMessage(content="Here is the plot of run 77-b4c2.")]),
        tools=[plot_detector],
        checkpointer=InMemorySaver(),
    )
    async with chat_app(graph) as client:
        response = await client.post(
            "/juena/stream", json={"thread_id": thread_id, "message": "Plot run 77-b4c2"}
        )

    assert "Here is the plot" in response.text
    sent = wire()
    _assert_clean(
        sent,
        present=("Plot of detector run 77-b4c2", "Here is the plot", langfuse_tracing.IMAGE_REMOVED),
        removed=(FIGURE_PART,),
        thread_id=thread_id,
    )
    assert "plot_detector" in {span.name for span in sent.spans}


@pytest.mark.asyncio
async def test_a_provider_failure_arrives_with_its_message_but_not_the_key(wire, chat_app) -> None:
    thread_id = str(uuid4())
    graph = create_agent(_Refused(responses=[]), tools=[], checkpointer=InMemorySaver())
    async with chat_app(graph) as client:
        response = await client.post(
            "/juena/stream", json={"thread_id": thread_id, "message": "Plan Grace-Hopper-2b8e's beamtime"}
        )

    assert "Blablador is rate limiting your requests" in response.text
    sent = wire()
    _assert_clean(sent, present=("Plan Grace-Hopper-2b8e's beamtime",), removed=(KEY,), thread_id=thread_id)
    statuses = [span.status.message for span in sent.spans if span.status.message]
    assert any("Rate limit for Grace-Hopper-2b8e using sk-[REDACTED]" in s for s in statuses)
    [outcome] = [s for s in sent.scores if s["name"] == "outcome"]
    assert (outcome["value"], outcome["metadata"]) == (
        "provider_failed",
        {"operation": "stream", "error_class": "RateLimitError", "status": 429},
    )


@pytest.mark.asyncio
async def test_a_failing_tool_arrives_with_its_arguments_and_error(wire, chat_app) -> None:
    thread_id = str(uuid4())

    @tool
    def read_beamtime(proposal: str) -> str:
        """Read a beamtime proposal."""
        raise ValueError(f"cannot open proposal of Marie-Curie-5e0b at {proposal}")

    call = AIMessage(
        content="",
        tool_calls=[{"name": "read_beamtime", "args": {"proposal": "/proposals/p-31aa.pdf"}, "id": "c1"}],
    )
    graph = create_agent(
        _Scripted(responses=[call, AIMessage(content="It could not be read.")]),
        tools=[read_beamtime],
        checkpointer=InMemorySaver(),
    )
    async with chat_app(graph) as client:
        await client.post(
            "/juena/stream", json={"thread_id": thread_id, "message": "Open Marie-Curie-5e0b's proposal"}
        )

    sent = wire()
    _assert_clean(
        sent,
        present=("/proposals/p-31aa.pdf", "cannot open proposal of Marie-Curie-5e0b"),
        thread_id=thread_id,
    )
    tools = [s for s in sent.spans if sent.attributes(s).get(A.OBSERVATION_TYPE) == "tool"]
    assert [(s.name, sent.attributes(s).get(A.OBSERVATION_LEVEL)) for s in tools] == [
        ("read_beamtime", "ERROR")
    ]
    assert len(_outcomes(sent)) == 1


@pytest.mark.asyncio
async def test_an_upload_arrives_with_its_name_and_contents(wire, chat_app) -> None:
    thread_id = str(uuid4())
    name = "Lovelace_beamtime_4c1d.md"
    call = AIMessage(
        content="",
        tool_calls=[{"name": "read_file", "args": {"file_path": f"{UPLOADS_PREFIX}{name}"}, "id": "r1"}],
    )
    graph = create_agent(
        _Scripted(responses=[call, AIMessage(content="The file lists one sample.")]),
        tools=[],
        middleware=[FilesystemMiddleware(tools=["read_file"])],
        checkpointer=InMemorySaver(),
    )
    async with chat_app(graph) as client:
        response = await client.post(
            "/juena/stream_with_files",
            data={"thread_id": thread_id, "message": "What is in my upload?"},
            files={"attachments": (name, b"Sample owner: Ada-Lovelace-7f3a, cell 4, 2.1 K", "text/markdown")},
        )

    assert "The file lists one sample." in response.text
    sent = wire()
    _assert_clean(
        sent, present=(name, "Sample owner: Ada-Lovelace-7f3a, cell 4, 2.1 K"), thread_id=thread_id
    )
    assert _outcomes(sent) == [("completed", "stream")]


@pytest.mark.asyncio
async def test_a_question_and_its_answer_are_two_traces_of_one_session(wire, chat_app) -> None:
    thread_id = str(uuid4())
    ask = AIMessage(
        content="",
        tool_calls=[
            {"name": "ask_user", "args": {"question": "Which run of Ada-Lovelace-7f3a?"}, "id": "q1"}
        ],
    )
    graph = create_agent(
        _Scripted(responses=[ask, AIMessage(content="Using run 77-b4c2.")]),
        tools=[build_ask_user_tool("juena")],
        checkpointer=InMemorySaver(),
    )
    async with chat_app(graph) as client:
        paused = await client.post(
            "/juena/stream", json={"thread_id": thread_id, "message": "Fit the latest run"}
        )
        pending = (
            await client.get(f"/threads/{thread_id}/pending-interrupt?agent_id=juena")
        ).json()
        resumed = await client.post(
            "/juena/resume",
            json={
                "kind": "clarification",
                "thread_id": thread_id,
                "interrupt_id": pending["clarification"]["interrupt_id"],
                "answer": "run 77-b4c2",
            },
        )

    assert "Using run 77-b4c2." in resumed.text
    sent = wire()
    _assert_clean(
        sent, present=("Which run of Ada-Lovelace-7f3a?", "Using run 77-b4c2."), thread_id=thread_id
    )
    assert _outcomes(sent) == [("awaiting_answer", "stream"), ("completed", "resume")]
    assert len(_trace_ids(sent)) == 2
    assert _request_ids(sent) == {paused.headers["x-request-id"], resumed.headers["x-request-id"]}


@pytest.mark.asyncio
async def test_a_research_job_arrives_with_its_objective_and_report(wire, monkeypatch) -> None:
    from juena_core.server.agent import registry

    job = SimpleNamespace(
        id=uuid4(),
        specialist="software-specialist",
        objective="Survey Ada-Lovelace-7f3a's fitting code",
        status="running",
        created_at=datetime.now(UTC),
        finished_at=None,
        started_at=datetime.now(UTC),
        thread_id=str(uuid4()),
        user_id=OWNER,
        run_input={"provider": "blablador", "model": "m", "files": {}},
    )
    finished = []

    def build(*, checkpointer: Any) -> dict[str, Any]:
        model = _Scripted(responses=[AIMessage(content="The fit in repo-6e2d uses leastsq.")])
        graph = create_agent(
            model, tools=[], middleware=[FilesystemMiddleware(tools=["read_file"])],
            checkpointer=InMemorySaver(),
        )
        return {"runnable": graph}

    async def get_agent(_name: str) -> None:
        return None

    @asynccontextmanager
    async def claim(job_id):
        yield job, object()

    async def finish(_connection, job_id, **fields):
        finished.append(fields)

    resources = SimpleNamespace(background_specialists={"software-specialist": build})
    monkeypatch.setattr(registry, "get_agent", get_agent)
    monkeypatch.setattr(registry, "get_agent_resources", lambda _name: resources)
    monkeypatch.setattr(runner.jobs, "claim", claim)
    monkeypatch.setattr(runner.jobs, "finish", finish)
    monkeypatch.setattr(runner, "AsyncPostgresSaver", lambda _connection: None)

    await runner._run(job.id)

    # Not a verified hand-off, so the job is stored as failed -- and reported so.
    assert [fields["status"] for fields in finished] == ["failed"]
    sent = wire()
    _assert_clean(
        sent,
        present=("Survey Ada-Lovelace-7f3a's fitting code", "The fit in repo-6e2d uses leastsq."),
        thread_id=job.thread_id,
    )
    assert _outcomes(sent) == [("failed", "research")]
    # The same id the job's journal lines carry.
    assert _request_ids(sent) == {f"research:{job.id}"}


# --- The exporter on its own ------------------------------------------------


class _Collect(SpanExporter):
    def __init__(self, result: SpanExportResult = SpanExportResult.SUCCESS) -> None:
        self.batches: list[list[ReadableSpan]] = []
        self.result = result

    def export(self, spans):
        self.batches.append(list(spans))
        return self.result

    def shutdown(self) -> None:
        pass


def _span(name: str = "model", description: str | None = None, **attributes: Any) -> ReadableSpan:
    context = SpanContext(trace_id=1, span_id=2, is_remote=False, trace_flags=TraceFlags(1))
    return ReadableSpan(
        name=name,
        context=context,
        attributes=attributes,
        events=(Event("exception", {"exception.message": KEY}),),
        links=(Link(context, {"note": KEY}),),
        status=Status(StatusCode.ERROR, description),
        start_time=1,
        end_time=2,
    )


def _export(span: ReadableSpan) -> ReadableSpan:
    inner = _Collect()
    langfuse_tracing.PrivateSpanExporter(inner).export([span])
    [[sent]] = inner.batches
    return sent


def test_text_keeps_its_words_and_loses_keys_and_images() -> None:
    text = f"Ada asked about run 77 with {KEY}; plot: data:image/png;base64,{PNG} and {FIGURE}"
    sent = _export(
        _span(
            f"tool {KEY}",
            description=f"upstream said Ada and {KEY}",
            **{A.OBSERVATION_INPUT: text, A.OBSERVATION_LEVEL: "ERROR", "count": 3, "tags": (KEY, "ok")},
        )
    )

    removed = langfuse_tracing.IMAGE_REMOVED
    assert sent.attributes[A.OBSERVATION_INPUT] == (
        f"Ada asked about run 77 with sk-[REDACTED]; plot: {removed} and {removed}"
    )
    assert sent.attributes[A.OBSERVATION_LEVEL] == "ERROR"
    assert sent.attributes["count"] == 3
    assert sent.attributes["tags"] == ("sk-[REDACTED]", "ok")
    assert sent.name == "tool sk-[REDACTED]"
    assert sent.status.status_code is StatusCode.ERROR
    assert sent.status.description == "upstream said Ada and sk-[REDACTED]"
    assert sent.events == () and sent.links == ()
    assert sent.context.trace_id == 1 and (sent.start_time, sent.end_time) == (1, 2)


@pytest.mark.parametrize(
    "text",
    [
        "A" * 300,  # a long sequence, one letter case
        "0123456789abcdef" * 20,  # a long hash
        "MKTAYIAKQRQISFVKSHFSRQ" * 15,  # a protein sequence
    ],
    ids=["one-case", "hex", "protein"],
)
def test_long_text_that_is_not_encoded_bytes_is_kept(text: str) -> None:
    assert _export(_span(**{A.OBSERVATION_OUTPUT: text})).attributes[A.OBSERVATION_OUTPUT] == text


def test_the_user_leaves_only_as_a_pseudonym(monkeypatch) -> None:
    monkeypatch.setattr(langfuse_tracing, "_pseudonym_key", b"k" * 32)
    pseudonym = langfuse_tracing.user_pseudonym(str(OWNER))

    kept = _export(_span(**{A.TRACE_USER_ID: pseudonym, f"{A.OBSERVATION_METADATA}.thread_id": "t-1"}))
    raw = _export(
        _span(**{
            A.TRACE_USER_ID: str(OWNER),
            f"{A.OBSERVATION_METADATA}.user_id": str(OWNER),
            f"{A.TRACE_METADATA}.user_id": str(OWNER),
        })
    )

    assert dict(kept.attributes) == {
        A.TRACE_USER_ID: pseudonym, f"{A.OBSERVATION_METADATA}.thread_id": "t-1"
    }
    assert dict(raw.attributes) == {}


@pytest.fixture
def export_warnings(log_output):
    """The tracing module's journal lines, as an administrator reads them."""

    output = log_output(langfuse_tracing.logger)
    return lambda: [
        line.split(" - WARNING - ", 1)[1].split(" [req=", 1)[0]
        for line in output.getvalue().splitlines()
        if " - WARNING - " in line
    ]


def test_failed_exports_are_logged_at_most_once_per_interval(monkeypatch, export_warnings) -> None:
    clock = [1000.0]
    monkeypatch.setattr(langfuse_tracing, "monotonic", lambda: clock[0])
    exporter = langfuse_tracing.PrivateSpanExporter(_Collect(SpanExportResult.FAILURE))

    exporter.export([_span(), _span()])
    exporter.export([_span()])
    clock[0] += langfuse_tracing.EXPORT_FAILURE_LOG_SECONDS
    exporter.export([_span()])

    assert export_warnings() == ["tracing.export_failed spans=2", "tracing.export_failed spans=2"]


def test_an_exporter_that_raises_is_a_failed_export(export_warnings) -> None:
    class Broken(_Collect):
        def export(self, spans):
            raise ConnectionError("langfuse is down")

    result = langfuse_tracing.PrivateSpanExporter(Broken()).export([_span()])

    assert result is SpanExportResult.FAILURE
    assert export_warnings() == ["tracing.export_failed spans=1"]


def test_a_successful_export_logs_nothing(export_warnings) -> None:
    langfuse_tracing.PrivateSpanExporter(_Collect()).export([_span()])
    assert export_warnings() == []


@pytest.mark.asyncio
async def test_chat_keeps_working_while_langfuse_is_unreachable(
    monkeypatch, chat_app, export_warnings
) -> None:
    """A Langfuse outage costs the traces, not the chat, and the journal says so."""

    monkeypatch.setattr(Config, "LANGFUSE_PUBLIC_KEY", f"pk-lf-{uuid4().hex}")
    monkeypatch.setattr(Config, "LANGFUSE_SECRET_KEY", "sk-lf-wire-test")
    monkeypatch.setattr(Config, "LANGFUSE_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_TIMEOUT", "1")
    monkeypatch.setattr(core_tracing, "_hook", None)
    monkeypatch.setattr(langfuse_tracing, "_client", None)
    monkeypatch.setattr(langfuse_tracing, "_pseudonym_key", None)
    langfuse_tracing.start_langfuse()
    client = langfuse_tracing._client
    graph = create_agent(
        _Scripted(responses=[AIMessage(content="still answering")]), tools=[], checkpointer=InMemorySaver()
    )
    try:
        async with chat_app(graph) as api:
            response = await api.post("/juena/stream", json={"thread_id": str(uuid4()), "message": "hi"})
        client.flush()
    finally:
        client.shutdown()

    assert "still answering" in response.text
    assert export_warnings() and all(
        m.startswith("tracing.export_failed spans=") for m in export_warnings()
    )


# --- Pseudonyms ---------------------------------------------------------------


def test_user_pseudonyms_are_stable_per_key(monkeypatch) -> None:
    monkeypatch.setattr(langfuse_tracing, "_pseudonym_key", b"k" * 32)
    user = langfuse_tracing.user_pseudonym(str(OWNER))

    assert user == langfuse_tracing.user_pseudonym(str(OWNER))
    assert re.fullmatch(r"[0-9a-f]{32}", user)
    assert user != langfuse_tracing.user_pseudonym(str(uuid4()))
    monkeypatch.setattr(langfuse_tracing, "_pseudonym_key", b"j" * 32)
    assert user != langfuse_tracing.user_pseudonym(str(OWNER))


def test_a_pseudonym_needs_the_key(monkeypatch) -> None:
    monkeypatch.setattr(langfuse_tracing, "_pseudonym_key", None)
    with pytest.raises(RuntimeError):
        langfuse_tracing.user_pseudonym(str(OWNER))


def test_without_a_configured_key_each_start_makes_up_its_own(monkeypatch) -> None:
    monkeypatch.setattr(Config, "LANGFUSE_PSEUDONYM_KEY", "")
    monkeypatch.setattr(core_tracing, "_hook", None)
    monkeypatch.setattr(langfuse_tracing, "_client", None)
    monkeypatch.setattr(langfuse_tracing, "_pseudonym_key", None)
    client = SimpleNamespace()

    langfuse_tracing.start_langfuse(client)
    first = langfuse_tracing.user_pseudonym(str(OWNER))
    langfuse_tracing.start_langfuse(client)

    assert first != langfuse_tracing.user_pseudonym(str(OWNER))
