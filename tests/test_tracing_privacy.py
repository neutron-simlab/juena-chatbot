"""What leaves the process for Langfuse, read off the wire.

Production traces carry no conversation text (src/juena/server/tracing.py).
These tests hold that to the bytes. The real `start_langfuse()` builds the real
client and OTLP exporter, aimed at a local HTTP server that records every
request the SDK makes. Chats run through core's real stream, upload and resume
routes with the chatbot's own error mapper; a research job through the real
runner. Each scenario puts sentinels where a user's words, a file, a tool's
arguments or output, an upstream error or a raw id would go, then searches every
recorded request for them -- span names, attributes, status descriptions,
events, links and resource included -- and decodes the spans to check what is
left.
"""

from __future__ import annotations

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
NAME = re.compile(r"[A-Za-z0-9_.:/-]{1,128}")
# The smallest valid PNG, as a user could paste it into a message.
PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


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
    resources: list[dict[str, Any]]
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
        spans, resources, scores = [], [], []
        for path, _headers, body in server.seen:
            if path == OTLP_PATH:
                request = ExportTraceServiceRequest.FromString(body)
                for resource_spans in request.resource_spans:
                    resources.append(
                        {i.key: _value(i.value) for i in resource_spans.resource.attributes}
                    )
                    for scope in resource_spans.scope_spans:
                        spans.extend(scope.spans)
            elif path == INGESTION_PATH:
                scores.extend(
                    event["body"] for event in json.loads(body)["batch"]
                    if event["type"] == "score-create"
                )
        return _Sent(list(server.seen), spans, resources, scores)

    yield sent
    client.shutdown()
    server.shutdown()
    server.server_close()


def _assert_private(sent: _Sent, *secrets: str, thread_id: str) -> None:
    """Nothing in ``secrets`` or a raw id left the process; only the allowlist did."""

    assert sent.spans, "the scenario sent no spans, so it proves nothing"
    for secret in (*secrets, thread_id, str(OWNER)):
        for path, headers, body in sent.requests:
            assert secret.encode() not in body, f"{secret!r} was sent to {path}"
            assert secret not in json.dumps(headers)
    for path, _headers, _body in sent.requests:
        assert path in (OTLP_PATH, INGESTION_PATH), f"unexpected request to {path}"
    for span in sent.spans:
        assert set(sent.attributes(span)) <= set(langfuse_tracing._ALLOWED)
        assert span.status.message == ""
        assert not span.events
        assert not span.links
        assert NAME.fullmatch(span.name)
    session = langfuse_tracing.pseudonym("session", thread_id)
    user = langfuse_tracing.pseudonym("user", str(OWNER))
    for span in sent.spans:
        attributes = sent.attributes(span)
        assert attributes[A.TRACE_SESSION_ID] == session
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
    """Blablador refuses, quoting the prompt and the user's name back."""

    def _refuse(self) -> None:
        upstream = httpx.Response(
            429, request=httpx.Request("POST", "https://api.blablador.fz-juelich.de/v1/chat")
        )
        raise openai.RateLimitError(
            "Rate limit for Grace-Hopper-2b8e on 'unpublished-sample-9d1f'",
            response=upstream,
            body={"prompt": "unpublished-sample-9d1f"},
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
async def test_a_completed_turn_sends_structure_timing_and_usage_but_no_text(wire, chat_app) -> None:
    thread_id = str(uuid4())
    answer = AIMessage(
        content="Ada-Lovelace-7f3a's notes describe the beam alignment.",
        usage_metadata={"input_tokens": 1234, "output_tokens": 56, "total_tokens": 1290},
    )
    graph = create_agent(_Scripted(responses=[answer]), tools=[], checkpointer=InMemorySaver())
    async with chat_app(graph) as client:
        response = await client.post(
            "/juena/stream",
            json={
                "thread_id": thread_id,
                "message": "Summarise Ada-Lovelace-7f3a's notes.",
            },
        )

    assert "beam alignment" in response.text
    sent = wire()
    _assert_private(sent, "Ada-Lovelace-7f3a", "beam alignment", thread_id=thread_id)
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
    assert {"model", "LangGraph"} <= {span.name for span in sent.spans}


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
    _assert_private(sent, PNG, thread_id=thread_id)
    assert _outcomes(sent) == [("completed", "stream")]


@pytest.mark.asyncio
async def test_a_provider_failure_sends_its_class_and_status_but_not_its_message(
    wire, chat_app
) -> None:
    thread_id = str(uuid4())
    graph = create_agent(_Refused(responses=[]), tools=[], checkpointer=InMemorySaver())
    async with chat_app(graph) as client:
        response = await client.post(
            "/juena/stream", json={"thread_id": thread_id, "message": "Plan Grace-Hopper-2b8e's beamtime"}
        )

    assert "Blablador is rate limiting your requests" in response.text
    sent = wire()
    _assert_private(sent, "Grace-Hopper-2b8e", "unpublished-sample-9d1f", thread_id=thread_id)
    [outcome] = [s for s in sent.scores if s["name"] == "outcome"]
    assert (outcome["value"], outcome["metadata"]) == (
        "provider_failed",
        {"operation": "stream", "error_class": "RateLimitError", "status": 429},
    )
    levels = {sent.attributes(span).get(A.OBSERVATION_LEVEL) for span in sent.spans}
    assert "ERROR" in levels
    assert any(span.status.code == span.status.STATUS_CODE_ERROR for span in sent.spans)


@pytest.mark.asyncio
async def test_a_failing_tool_is_visible_by_level_without_its_arguments_or_error(
    wire, chat_app
) -> None:
    thread_id = str(uuid4())

    @tool
    def read_beamtime(proposal: str) -> str:
        """Read a beamtime proposal."""
        raise ValueError(f"cannot open proposal of Marie-Curie-5e0b at {proposal}")

    call = AIMessage(
        content="",
        tool_calls=[
            {"name": "read_beamtime", "args": {"proposal": "/home/mcurie-31aa/p.pdf"}, "id": "c1"}
        ],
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
    _assert_private(sent, "Marie-Curie-5e0b", "mcurie-31aa", thread_id=thread_id)
    tools = [s for s in sent.spans if sent.attributes(s).get(A.OBSERVATION_TYPE) == "tool"]
    assert [(s.name, sent.attributes(s).get(A.OBSERVATION_LEVEL)) for s in tools] == [
        ("read_beamtime", "ERROR")
    ]
    assert len(_outcomes(sent)) == 1


@pytest.mark.asyncio
async def test_an_upload_sends_neither_its_name_nor_its_contents(wire, chat_app) -> None:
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
    _assert_private(
        sent, "Lovelace_beamtime_4c1d", "Ada-Lovelace-7f3a", "cell 4", thread_id=thread_id
    )
    assert "read_file" in {span.name for span in sent.spans}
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
    _assert_private(sent, "Ada-Lovelace-7f3a", "77-b4c2", thread_id=thread_id)
    assert _outcomes(sent) == [("awaiting_answer", "stream"), ("completed", "resume")]
    assert len(_trace_ids(sent)) == 2
    assert _request_ids(sent) == {paused.headers["x-request-id"], resumed.headers["x-request-id"]}


@pytest.mark.asyncio
async def test_a_research_job_is_traced_without_its_objective_or_report(
    wire, monkeypatch
) -> None:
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
    _assert_private(sent, "Ada-Lovelace-7f3a", "repo-6e2d", thread_id=job.thread_id)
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


def _span(name: str = "model", **attributes: Any) -> ReadableSpan:
    context = SpanContext(trace_id=1, span_id=2, is_remote=False, trace_flags=TraceFlags(1))
    return ReadableSpan(
        name=name,
        context=context,
        attributes=attributes,
        events=(Event("exception", {"exception.message": "Ada-Lovelace-7f3a"}),),
        links=(Link(context, {"note": "Ada-Lovelace-7f3a"}),),
        status=Status(StatusCode.ERROR, "upstream said Ada-Lovelace-7f3a"),
        start_time=1,
        end_time=2,
    )


def test_the_exporter_keeps_only_allowlisted_attributes_of_the_right_shape() -> None:
    inner = _Collect()
    kept = {
        A.OBSERVATION_TYPE: "generation",
        A.OBSERVATION_LEVEL: "ERROR",
        A.OBSERVATION_USAGE_DETAILS: '{"input": 12, "output": 3}',
        A.RELEASE: "release-3f2a9c1",
        f"{A.TRACE_METADATA}.juena_request_id": "0123456789abcdef",
    }
    dropped = {
        A.OBSERVATION_INPUT: "Ada-Lovelace-7f3a",
        A.OBSERVATION_OUTPUT: "Ada-Lovelace-7f3a",
        A.OBSERVATION_STATUS_MESSAGE: "Ada-Lovelace-7f3a",
        f"{A.OBSERVATION_METADATA}.thread_id": "Ada-Lovelace-7f3a",
    }
    wrong_shape = {
        A.TRACE_SESSION_ID: "Ada-Lovelace-7f3a",  # a raw id, not a pseudonym
        A.OBSERVATION_LEVEL: "Ada-Lovelace-7f3a",
        A.OBSERVATION_USAGE_DETAILS: '{"note": "Ada-Lovelace-7f3a"}',
        A.OBSERVATION_MODEL: "model of Ada Lovelace",
    }

    for attributes in (kept, dropped, wrong_shape):
        langfuse_tracing.PrivateSpanExporter(inner).export([_span(**attributes)])

    [sent_kept], [sent_dropped], [sent_wrong] = inner.batches
    assert dict(sent_kept.attributes) == kept
    assert dict(sent_dropped.attributes) == {}
    assert dict(sent_wrong.attributes) == {}
    for span in (sent_kept, sent_dropped, sent_wrong):
        assert span.events == () and span.links == ()
        assert span.status.status_code is StatusCode.ERROR
        assert span.status.description is None
        assert span.context.trace_id == 1 and (span.start_time, span.end_time) == (1, 2)


@pytest.mark.parametrize("name", ["read_file", "LangGraph", "alias-fast", "openai/gpt-oss"])
def test_code_names_pass(name: str) -> None:
    inner = _Collect()
    langfuse_tracing.PrivateSpanExporter(inner).export([_span(name)])
    assert inner.batches[0][0].name == name


@pytest.mark.parametrize(
    "name", ["Ada Lovelace", "ada@example.org", "notes.md (copy)", "x" * 129, ""]
)
def test_other_span_names_are_replaced(name: str) -> None:
    inner = _Collect()
    langfuse_tracing.PrivateSpanExporter(inner).export([_span(name)])
    assert inner.batches[0][0].name == "span"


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


def test_pseudonyms_are_stable_per_key_and_separate_per_domain(monkeypatch) -> None:
    monkeypatch.setattr(langfuse_tracing, "_pseudonym_key", b"k" * 32)
    user = langfuse_tracing.pseudonym("user", str(OWNER))

    assert user == langfuse_tracing.pseudonym("user", str(OWNER))
    assert re.fullmatch(r"[0-9a-f]{32}", user)
    assert user != langfuse_tracing.pseudonym("session", str(OWNER))
    monkeypatch.setattr(langfuse_tracing, "_pseudonym_key", b"j" * 32)
    assert user != langfuse_tracing.pseudonym("user", str(OWNER))


def test_a_pseudonym_needs_the_key(monkeypatch) -> None:
    monkeypatch.setattr(langfuse_tracing, "_pseudonym_key", None)
    with pytest.raises(RuntimeError):
        langfuse_tracing.pseudonym("user", str(OWNER))


def test_without_a_configured_key_each_start_makes_up_its_own(monkeypatch) -> None:
    monkeypatch.setattr(Config, "LANGFUSE_PSEUDONYM_KEY", "")
    monkeypatch.setattr(core_tracing, "_hook", None)
    monkeypatch.setattr(langfuse_tracing, "_client", None)
    monkeypatch.setattr(langfuse_tracing, "_pseudonym_key", None)
    client = SimpleNamespace()

    langfuse_tracing.start_langfuse(client)
    first = langfuse_tracing.pseudonym("user", str(OWNER))
    langfuse_tracing.start_langfuse(client)

    assert first != langfuse_tracing.pseudonym("user", str(OWNER))
