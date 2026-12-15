"""Send every agent run to the self-hosted Langfuse (deploy/langfuse/), without its text.

Switched on by LANGFUSE_TRACING. Core attaches whatever `_run_tracing` returns
to each run it starts (`juena_core.tracing`); the research runner asks for the
same thing for its background jobs.

What a trace is: one graph invocation. A new message, the answer to an
`ask_user` question or a sandbox approval, and each research job are separate
traces, grouped in Langfuse by a pseudonym of the chat (session) and of the
user.

What a trace holds is decided here, at transport. Langfuse's LangChain handler
records prompts, answers, tool inputs and outputs, and copies error messages
into span statuses. `PrivateSpanExporter` sends Langfuse only an allowlist of
attributes, each checked against the shape it must have, plus span names that
look like code identifiers. It drops status descriptions, events and links.
Whatever the SDK or a library adds, nothing else leaves the process. What is
kept: the run's structure (graph, node, tool and model names), timings, token
usage, error levels, release and environment, keyed pseudonyms, and the request
id that links a trace to the journal. Core's run report adds the outcome and
the server time to first answer as scores.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from functools import partial
from importlib.metadata import version
from time import monotonic
from typing import Any

from langfuse import Langfuse, LangfuseOtelSpanAttributes as A
from langfuse.langchain import CallbackHandler
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import Status

from juena_core.log import current_request_id, get_logger
from juena_core.tracing import RunReport, RunTracing, configure_tracing

from juena.core.config import Config

__all__ = [
    "PrivateSpanExporter",
    "build_client",
    "langfuse_lifespan",
    "pseudonym",
    "start_langfuse",
]

logger = get_logger(__name__)

_client: Langfuse | None = None
_pseudonym_key: bytes | None = None

#: How often at most an export failure is logged.
EXPORT_FAILURE_LOG_SECONDS = 60.0

_IDENTIFIER = re.compile(r"[A-Za-z0-9_.:/-]{1,128}")
_PSEUDONYM = re.compile(r"[0-9a-f]{32}")
_REQUEST_ID = re.compile(r"(research:)?[0-9a-f-]{16,36}")
_TIMESTAMP = re.compile(r'"?\d{4}-\d{2}-\d{2}T[0-9:.]+(Z|[+-]\d{2}:?\d{2})?"?')
_LEVELS = frozenset({"DEBUG", "DEFAULT", "WARNING", "ERROR"})


def _identifier(value: Any) -> bool:
    return isinstance(value, str) and _IDENTIFIER.fullmatch(value) is not None


def _matches(pattern: re.Pattern[str]) -> Callable[[Any], bool]:
    return lambda value: isinstance(value, str) and pattern.fullmatch(value) is not None


def _numbers(value: Any) -> bool:
    """A JSON object of numbers, as Langfuse writes usage and cost details."""

    try:
        parsed = json.loads(value) if isinstance(value, str) else None
    except ValueError:
        return False
    return isinstance(parsed, dict) and all(
        _identifier(key) and isinstance(number, (int, float)) and not isinstance(number, bool)
        for key, number in parsed.items()
    )


#: The only attributes sent to Langfuse, each with the shape it must have.
#: Anything else -- input, output, status messages, model parameters, raw
#: thread ids that LangChain copies into metadata -- is dropped.
_ALLOWED: dict[str, Callable[[Any], bool]] = {
    A.TRACE_SESSION_ID: _matches(_PSEUDONYM),
    A.TRACE_USER_ID: _matches(_PSEUDONYM),
    A.TRACE_NAME: _identifier,
    A.OBSERVATION_TYPE: _identifier,
    A.OBSERVATION_LEVEL: lambda value: value in _LEVELS,
    A.OBSERVATION_MODEL: _identifier,
    A.OBSERVATION_USAGE_DETAILS: _numbers,
    A.OBSERVATION_COST_DETAILS: _numbers,
    A.OBSERVATION_COMPLETION_START_TIME: _matches(_TIMESTAMP),
    A.ENVIRONMENT: _identifier,
    A.RELEASE: _identifier,
    A.IS_APP_ROOT: lambda value: isinstance(value, bool),
    A.AS_ROOT: lambda value: isinstance(value, bool),
    f"{A.OBSERVATION_METADATA}.langgraph_node": _identifier,
    f"{A.OBSERVATION_METADATA}.juena_request_id": _matches(_REQUEST_ID),
    f"{A.TRACE_METADATA}.juena_request_id": _matches(_REQUEST_ID),
}


class PrivateSpanExporter(SpanExporter):
    """Send Langfuse only what may leave the process; note failed exports.

    Wraps the exporter that does the transport. Each span is rebuilt from its
    name (if it looks like a code identifier), its timing, its ids, its status
    code without description, its resource, and the allowlisted attributes.
    Events and links are dropped. A failed export is logged as
    ``tracing.export_failed`` at most once per ``EXPORT_FAILURE_LOG_SECONDS``,
    so an administrator sees in the journal that Langfuse missed runs: Langfuse
    cannot count runs it never received.
    """

    def __init__(self, exporter: SpanExporter) -> None:
        """Wrap ``exporter``.

        Args:
            exporter: Sends the rebuilt spans.
        """

        self._exporter = exporter
        self._lock = threading.Lock()
        self._failed_spans = 0
        self._last_logged: float | None = None

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Rebuild and send ``spans``.

        Args:
            spans: One batch from the span processor.

        Returns:
            The wrapped exporter's result; FAILURE if it raised.
        """

        try:
            result = self._exporter.export([_private(span) for span in spans])
        except Exception:  # noqa: BLE001 - an exporter fault must not reach the app
            result = SpanExportResult.FAILURE
        if result is not SpanExportResult.SUCCESS:
            self._note_failure(len(spans))
        return result

    def shutdown(self) -> None:
        """Shut the wrapped exporter down."""

        self._exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Flush the wrapped exporter.

        Args:
            timeout_millis: How long to wait.

        Returns:
            Whether the flush finished in time.
        """

        return self._exporter.force_flush(timeout_millis=timeout_millis)

    def _note_failure(self, count: int) -> None:
        with self._lock:
            self._failed_spans += count
            now = monotonic()
            if self._last_logged is not None and now - self._last_logged < EXPORT_FAILURE_LOG_SECONDS:
                return
            failed, self._failed_spans, self._last_logged = self._failed_spans, 0, now
        logger.warning("tracing.export_failed spans=%d", failed)


def _private(span: ReadableSpan) -> ReadableSpan:
    """``span`` with nothing but what may be sent to Langfuse."""

    attributes = {
        key: value
        for key, value in (span.attributes or {}).items()
        if (check := _ALLOWED.get(key)) is not None and check(value)
    }
    return ReadableSpan(
        name=span.name if _identifier(span.name) else "span",
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=attributes,
        events=(),
        links=(),
        kind=span.kind,
        status=Status(span.status.status_code),
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


def pseudonym(domain: str, value: str) -> str:
    """A stable keyed pseudonym of ``value``, separate per ``domain``.

    HMAC-SHA256 with ``LANGFUSE_PSEUDONYM_KEY``. Only someone holding the key
    can link a pseudonym back to an id; a chat and a user with the same id get
    unrelated pseudonyms.

    Args:
        domain: ``"session"`` or ``"user"``.
        value: The raw id.

    Returns:
        32 hex characters.

    Raises:
        RuntimeError: :func:`start_langfuse` has not set the key.
    """

    if _pseudonym_key is None:
        raise RuntimeError("start_langfuse() has not been called")
    digest = hmac.new(_pseudonym_key, f"{domain}:{value}".encode(), hashlib.sha256)
    return digest.hexdigest()[:32]


def build_client(
    *,
    span_exporter: SpanExporter | None = None,
    tracer_provider: TracerProvider | None = None,
) -> Langfuse:
    """Build the Langfuse client with JüNA's privacy exporter.

    The client is built from ``Config`` explicitly rather than letting the SDK
    read its own environment variables: one place decides where traces go.
    Media upload is switched off before the client exists: the SDK would
    otherwise upload any base64 media it finds in a prompt.

    Args:
        span_exporter: Does the transport; None sends OTLP to
            ``LANGFUSE_BASE_URL`` the way the SDK's default exporter does.
            Tests pass an in-memory exporter. Either way it is wrapped in
            :class:`PrivateSpanExporter`.
        tracer_provider: The provider to add Langfuse's processor to; None
            lets the SDK create one.

    Returns:
        The client.
    """

    os.environ["LANGFUSE_MEDIA_UPLOAD_ENABLED"] = "false"
    public_key = Config.LANGFUSE_PUBLIC_KEY or ""
    if span_exporter is None:
        credentials = f"{public_key}:{Config.LANGFUSE_SECRET_KEY}".encode()
        span_exporter = OTLPSpanExporter(
            endpoint=f"{(Config.LANGFUSE_BASE_URL or '').rstrip('/')}/api/public/otel/v1/traces",
            headers={
                "Authorization": "Basic " + base64.b64encode(credentials).decode("ascii"),
                "x-langfuse-sdk-name": "python",
                "x-langfuse-sdk-version": version("langfuse"),
                "x-langfuse-public-key": public_key,
            },
        )
    return Langfuse(
        public_key=public_key,
        secret_key=Config.LANGFUSE_SECRET_KEY,
        base_url=Config.LANGFUSE_BASE_URL,
        tracing_enabled=True,
        environment=Config.ENVIRONMENT,
        release=Config.JUENA_RELEASE,
        span_exporter=PrivateSpanExporter(span_exporter),
        tracer_provider=tracer_provider,
    )


def start_langfuse(client: Langfuse | None = None) -> None:
    """Create the Langfuse client and hand core the per-run hook.

    Call before the app is built, so the very first run carries the handler.
    Without ``LANGFUSE_PSEUDONYM_KEY``, which only development allows, a key
    is made up for this process: pseudonyms then change at every restart.

    Args:
        client: A ready client; None calls :func:`build_client`.
    """

    global _client, _pseudonym_key
    key = Config.LANGFUSE_PSEUDONYM_KEY
    if key:
        _pseudonym_key = key.encode()
    else:
        _pseudonym_key = secrets.token_bytes(32)
        logger.info("No LANGFUSE_PSEUDONYM_KEY: tracing pseudonyms change when the server restarts")
    _client = client or build_client()
    configure_tracing(_run_tracing)


def _run_tracing(*, thread_id: str, user_id: str) -> RunTracing:
    """Give one invocation its own handler, pseudonyms and request id.

    A new handler per invocation, so two users' requests share no handler
    state, and an answer to an interrupt reliably starts a new trace in the same
    session rather than sometimes continuing an old one.

    `run_inline = True` puts the session and user on every span, not only the
    root. Without it, in async runs LangChain calls this synchronous handler on
    a worker thread inside a throwaway copy of the context, so the session and
    user set by the root are lost. Child spans then arrive unattributed, and
    Langfuse's per-user and per-session totals undercount.

    The request id is read here, inside the request or research job that starts
    the run, so a trace names the id its journal lines carry.
    """

    handler = CallbackHandler(public_key=Config.LANGFUSE_PUBLIC_KEY)
    handler.run_inline = True
    session = pseudonym("session", thread_id)
    metadata = {
        "langfuse_session_id": session,
        "langfuse_user_id": pseudonym("user", user_id),
    }
    if (request_id := current_request_id()) is not None:
        metadata["juena_request_id"] = request_id
    return RunTracing(
        callbacks=(handler,),
        metadata=metadata,
        on_finished=partial(_record_outcome, handler, session),
    )


def _record_outcome(handler: CallbackHandler, session: str, report: RunReport) -> None:
    """Attach how a run ended to its trace, as scores.

    Scores travel through Langfuse's ingestion API, not the span exporter, so
    they carry only what is set here: fixed names, the outcome, the operation,
    an error class and HTTP status, and a duration. A run that never reached
    the graph has no trace; its outcome is attached to the session instead.

    Args:
        handler: The run's handler, which knows its trace.
        session: The run's session pseudonym.
        report: Core's report.
    """

    if _client is None:
        return
    target = (
        {"trace_id": handler.last_trace_id}
        if handler.last_trace_id
        else {"session_id": session}
    )
    metadata: dict[str, Any] = {"operation": report.operation}
    if report.error_class is not None:
        metadata["error_class"] = report.error_class
    if report.status is not None:
        metadata["status"] = report.status
    _client.create_score(
        name="outcome", value=report.outcome, data_type="CATEGORICAL", metadata=metadata, **target
    )
    if report.server_first_answer_seconds is not None:
        _client.create_score(
            name="server_first_answer_seconds",
            value=report.server_first_answer_seconds,
            data_type="NUMERIC",
            **target,
        )


@asynccontextmanager
async def langfuse_lifespan() -> AsyncGenerator[None, None]:
    """Flush buffered spans when the server stops.

    uvicorn runs this only after the open requests have ended, and a chat
    request ends only once its graph has finished cancelling its nodes (core's
    `AgentStreamResponse`). Entered first among the extra lifespans, it also
    unwinds last: by then research has been cancelled and the sandbox stopped,
    and their final spans are in the buffer too. Spans still buffered when the
    process is killed rather than stopped are lost.

    Yields:
        Nothing; the server runs inside this block.
    """

    try:
        yield
    finally:
        if _client is not None:
            # A blocking HTTP flush; keep it off the event loop.
            await asyncio.to_thread(_client.shutdown)
