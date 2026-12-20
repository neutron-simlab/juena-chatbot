"""Send the agent runs of users who share their chats to the self-hosted Langfuse.

Switched on by LANGFUSE_TRACING. Core attaches whatever `_run_tracing` returns
to each run it starts (`juena_core.tracing`); the research runner asks for the
same thing for its background jobs.

Only users who turned on "Include my chats in JüNA's evaluations" in My
profile are traced (`juena.server.evaluation_sharing` keeps the list here with
`start_sharing` and `stop_sharing`). Everyone else's runs get no handler, so
nothing of them leaves the process. A run that is in progress when its user
stops sharing stops sending at once: Langfuse asks `_shared_span` about every
span as it ends.

What a trace is: one graph invocation. A new message, the answer to an
`ask_user` question or a sandbox approval, and each research job are separate
traces, grouped in Langfuse by the chat (session) and the user.

What a trace holds: the full text -- prompts, answers, tool calls and their
results, error messages -- so an administrator can see what a user saw when
they report a problem. `PrivateSpanExporter` cleans every span just before it
leaves the process: credentials are masked with the journal's redaction,
images and other base64 payloads are replaced by a marker, and the user appears
only as a keyed pseudonym. The chat's thread id is kept, so a chat a user
reports can be found. Core's run report adds the outcome and the server time
to first answer as scores, and the request id links a trace to the journal.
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
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from functools import partial
from importlib.metadata import version
from time import monotonic
from typing import Any

from langfuse import Langfuse, LangfuseOtelSpanAttributes as A, is_default_export_span
from langfuse.langchain import CallbackHandler
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import Status

from juena_core.log import current_request_id, get_logger, redact
from juena_core.tracing import RunReport, RunTracing, configure_tracing

from juena.core.config import Config
from juena.server.trace_read_pages import WITHHELD, render_json_page

__all__ = [
    "PrivateSpanExporter",
    "build_client",
    "is_sharing",
    "langfuse_lifespan",
    "start_langfuse",
    "start_sharing",
    "stop_sharing",
    "user_pseudonym",
]

logger = get_logger(__name__)

_client: Langfuse | None = None
_pseudonym_key: bytes | None = None
#: Raw user id -> pseudonym of every user who has run something in this
#: process. Never evicted, so a long research job's owner is still replaced
#: when its spans are exported; it grows only with the number of accounts.
_known_users: dict[str, str] = {}
#: Pseudonyms of the users whose runs are traced. Kept in memory because the
#: hook is called from core's plain (non-async) code and cannot wait for the
#: database; JüNA runs one server process, so one copy is enough.
_sharing: set[str] = set()

#: How often at most an export failure is logged.
EXPORT_FAILURE_LOG_SECONDS = 60.0

_PSEUDONYM = re.compile(r"[0-9a-f]{32}")
#: A user id as JüNA writes it; replaced by its pseudonym wherever it appears.
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
#: Keys of the services users store in JüNA, which the journal's redaction
#: does not know: Tavily, Context7, and Blablador (Helmholtz Codebase, i.e.
#: GitLab, personal access tokens, with or without an instance prefix).
_PROVIDER_KEY = re.compile(r"\b(tvly|ctx7sk|glpat)-[A-Za-z0-9_.-]{8,}")
#: A field whose text value is a credential, as the journal's redaction
#: decides it for ``key=value`` text. Ids are left alone.
_SECRET_FIELD = re.compile(
    r"token|secret|passw(?:or)?d|api[_-]?key|apikey|session|cookie|authorization",
    re.IGNORECASE,
)
#: SAML binding parameters, which the journal's redaction also masks by name.
#: ``Signature`` only as SAML writes it: a lowercase ``signature`` is a
#: function's signature in a repository answer.
_SAML_FIELDS = frozenset({"samlrequest", "samlresponse", "relaystate", "sigalg"})
#: Attributes the SDK names after a metadata field: ``<prefix>.<field>``.
_METADATA_PREFIXES = (f"{A.OBSERVATION_METADATA}.", f"{A.TRACE_METADATA}.")
#: An inline image, as a pasted message or a model's multimodal input holds it.
_DATA_URI = re.compile(r"data:[A-Za-z0-9.+/-]+;base64,[A-Za-z0-9+/=]+")
#: A long base64 run outside a data URI or an image block.
_BASE64_RUN = re.compile(r"[A-Za-z0-9+/]{256,}={0,2}")
#: Content blocks that carry an image's bytes, in LangChain's, OpenAI's and
#: Anthropic's shapes (Anthropic's bytes sit in a nested ``base64`` source).
_IMAGE_BLOCKS = frozenset({"image", "image_url", "input_image", "media", "base64"})
_IMAGE_FIELDS = ("base64", "data")
IMAGE_REMOVED = "[image removed]"
REDACTED = "[REDACTED]"
#: What JSON allows around a value.
_JSON_WHITESPACE = " \t\n\r"
#: The status line deepagents' ``read_file`` puts above the verbatim file,
#: e.g. ``@@ lines 1-4 of 4 @@``; only notices come before it.
_READ_HEADER = re.compile(
    r"^@@ lines (?P<start>[0-9]+)-(?P<end>[0-9]+)(?: of (?P<total>[0-9]+))?"
    r"(?P<details>(?: \| [^\n]*)?) @@\n", re.MULTILINE,
)
#: Resource attributes sent along: what produced the spans, nothing about the host.
_RESOURCE_KEYS = frozenset({
    "service.name",
    "telemetry.sdk.language",
    "telemetry.sdk.name",
    "telemetry.sdk.version",
    A.ENVIRONMENT,
    A.RELEASE,
})


def _looks_binary(run: str) -> bool:
    """Encoded bytes mix all three; a hash, a sequence or a word does not."""

    return (
        any(c.islower() for c in run)
        and any(c.isupper() for c in run)
        and any(c.isdigit() for c in run)
    )


def _pseudonymized(match: re.Match[str]) -> str:
    return _known_users.get(match.group(), match.group())


def _clean_text(text: str) -> str:
    """``text`` without images, credentials or raw user ids."""

    text = _DATA_URI.sub(IMAGE_REMOVED, text)
    text = _BASE64_RUN.sub(
        lambda match: IMAGE_REMOVED if _looks_binary(match.group()) else match.group(), text
    )
    text = _PROVIDER_KEY.sub(r"\1-[REDACTED]", redact(text))
    return _UUID.sub(_pseudonymized, text)


def _secret_field(field: str) -> bool:
    """Whether a field's text value is a credential."""

    if field == "Signature" or field.lower() in _SAML_FIELDS:
        return True
    return _SECRET_FIELD.search(field) is not None and not field.lower().endswith("id")


def _masked(value: Any) -> Any:
    """A credential field's value: text masked whole, numbers kept."""

    if isinstance(value, str):
        return REDACTED
    if isinstance(value, (list, tuple)):
        return tuple(_masked(item) for item in value)
    return value


def _field_mask(key: str, name: str | None, kind: str | None, complete: bool) -> str | None:
    """Mask a string field using its containing object's visible name and type."""
    if _secret_field(key) or (key == "value" and name is not None and _secret_field(name)):
        return REDACTED
    if key in _IMAGE_FIELDS and kind in _IMAGE_BLOCKS:
        return IMAGE_REMOVED
    if not complete and (key == "value" or key in _IMAGE_FIELDS):
        # The deciding name or type may be outside the visible page.
        return WITHHELD
    return None


def _clean_tree(value: Any, mask: str | None = None) -> Any:
    """A parsed JSON value, cleaned leaf by leaf so it stays valid JSON.

    Numbers and booleans are kept as they are, token counts included. Every
    string inside a credential field is masked, however deeply nested (an HTTP
    archive's ``cookies`` is a list of name/value objects), and so is the
    ``value`` of a ``{"name": <credential>, "value": ...}`` pair (its
    headers). Any other string is cleaned as text, or as JSON again if it holds
    JSON (a tool's structured output). An image block keeps its type and
    loses its bytes, however few.
    """

    if isinstance(value, dict):
        name = value.get("name")
        kind = value.get("type")
        name = name if isinstance(name, str) else None
        kind = kind if isinstance(kind, str) else None
        lines = _legacy_json_lines(value) if mask is None else None
        return {
            key: lines if key == "content" and lines is not None
            else _clean_tree(item, mask or _field_mask(key, name, kind, True))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_clean_tree(item, mask) for item in value]
    if isinstance(value, str):
        return mask if mask is not None else _clean_string(value)
    return value


def _read_page(body: str, *, first: bool, last: bool, clipped: bool) -> str | None:
    return render_json_page(
        body, first=first, last=last, clipped=clipped,
        field_mask=_field_mask, clean_string=_clean_string,
    )


def _legacy_json_lines(file: dict) -> list[str] | None:
    """Older FileData stores a source line per element; clean it in document context."""
    lines = file.get("content")
    if not isinstance(lines, list) or "created_at" not in file or "modified_at" not in file:
        return None
    if not all(isinstance(line, str) for line in lines):
        return None
    source = "\n".join(lines)
    if not source.lstrip(_JSON_WHITESPACE).startswith(("{", "[")):
        return None
    page = _read_page(source, first=True, last=True, clipped=False)
    return page.split("\n") if page is not None else None


def _clean_string(text: str) -> str:
    """A string attribute or JSON leaf: JSON cleaned as a tree, else as text.

    A file as ``read_file`` returns it (notices and a status line above the
    verbatim file) keeps those lines, and a JSON file below them is cleaned as
    JSON too.
    """

    header = _READ_HEADER.search(text)
    if header is not None:
        body = text[header.end():]
        first = header["start"] == "1"
        clipped = "truncated mid-line" in header["details"]
        last = header["total"] == header["end"] and not clipped
        if first and last:
            cleaned = _clean_json(body)
        else:
            cleaned = _read_page(body, first=first, last=last, clipped=clipped)
        if cleaned is not None:
            return _clean_text(text[:header.end()]) + cleaned
    cleaned = _clean_json(text)
    return _clean_text(text) if cleaned is None else cleaned


def _clean_json(text: str) -> str | None:
    """``text`` cleaned as a tree if it is one JSON value, else None."""

    body = text.strip(_JSON_WHITESPACE)
    if body[:1] not in ("{", "[", '"'):
        return None
    try:
        parsed = json.loads(body)
    except ValueError:
        return None
    start = len(text) - len(text.lstrip(_JSON_WHITESPACE))
    cleaned = json.dumps(_clean_tree(parsed), ensure_ascii=False)
    return text[:start] + cleaned + text[start + len(body):]


def _clean_attribute(key: str, value: Any) -> Any:
    """An attribute's value; a metadata field that holds a credential is masked."""

    if key.startswith(_METADATA_PREFIXES) and _secret_field(key.rsplit(".", 1)[-1]):
        return _masked(value)
    return _clean(value)


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        return _clean_string(value)
    if isinstance(value, (list, tuple)):
        return tuple(_clean(item) for item in value)
    return value


def _kept(key: str, value: Any) -> bool:
    """Whether an attribute may be sent at all: the user only as a pseudonym."""

    if key == A.TRACE_USER_ID:
        return isinstance(value, str) and _PSEUDONYM.fullmatch(value) is not None
    return True


class PrivateSpanExporter(SpanExporter):
    """Clean every span before it is sent; note failed exports.

    Wraps the exporter that does the transport. Each span is rebuilt with its
    text attributes and status description cleaned (no credentials, no
    images), without raw user ids, and without events and links, which the
    SDK does not use. A failed export is logged as ``tracing.export_failed``
    at most once per ``EXPORT_FAILURE_LOG_SECONDS``, so an administrator sees
    in the journal that Langfuse missed runs: Langfuse cannot count runs it
    never received.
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
        """Clean and send ``spans``.

        Args:
            spans: One batch from the span processor.

        Returns:
            The wrapped exporter's result; FAILURE if sending raised or no
            span could be cleaned. A span that cannot be cleaned is left out
            and counted as failed.
        """

        cleaned = []
        for span in spans:
            try:
                cleaned.append(_cleaned(span))
            except Exception:  # noqa: BLE001, S110 - never sent uncleaned; counted below
                pass
        dropped = len(spans) - len(cleaned)
        if spans and not cleaned:
            result = SpanExportResult.FAILURE
        else:
            try:
                result = self._exporter.export(cleaned)
            except Exception:  # noqa: BLE001 - an exporter fault must not reach the app
                result = SpanExportResult.FAILURE
        if result is not SpanExportResult.SUCCESS:
            dropped = len(spans)
        if dropped:
            self._note_failure(dropped)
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


def _cleaned(span: ReadableSpan) -> ReadableSpan:
    """``span`` as it may be sent to Langfuse."""

    attributes = {key: _clean_attribute(key, value) for key, value in (span.attributes or {}).items()}
    attributes = {key: value for key, value in attributes.items() if _kept(key, value)}
    description = span.status.description
    scope = span.instrumentation_scope
    return ReadableSpan(
        name=_clean_text(span.name),
        context=span.context,
        parent=span.parent,
        resource=Resource(
            {k: v for k, v in span.resource.attributes.items() if k in _RESOURCE_KEYS}
        ),
        attributes=attributes,
        events=(),
        links=(),
        kind=span.kind,
        status=Status(
            span.status.status_code,
            _clean_text(description) if description else None,
        ),
        start_time=span.start_time,
        end_time=span.end_time,
        # Langfuse's SDK name, version and the project's public key, which is
        # no secret: the SDK sends it in a header too.
        instrumentation_scope=scope and InstrumentationScope(
            scope.name,
            scope.version,
            scope.schema_url,
            {k: v for k, v in (scope.attributes or {}).items() if k == "public_key"},
        ),
    )


def user_pseudonym(user_id: str) -> str:
    """A stable keyed pseudonym of a user id.

    HMAC-SHA256 with ``LANGFUSE_PSEUDONYM_KEY``. Only someone holding the key
    can link a pseudonym back to the user. The exporter replaces the raw id by
    this pseudonym wherever it appears in a span.

    Args:
        user_id: The raw id.

    Returns:
        32 hex characters.

    Raises:
        RuntimeError: :func:`start_langfuse` has not set the key.
    """

    if _pseudonym_key is None:
        raise RuntimeError("start_langfuse() has not been called")
    digest = hmac.new(_pseudonym_key, f"user:{user_id}".encode(), hashlib.sha256)
    pseudonym = digest.hexdigest()[:32]
    # Remembered so the exporter can replace the raw id wherever a run's spans
    # repeat it: in metadata, paths, tool output.
    _known_users[user_id] = pseudonym
    return pseudonym


def start_sharing(user_id: str) -> None:
    """Trace this user's runs from their next one on.

    Args:
        user_id: The raw id.
    """

    _sharing.add(user_pseudonym(user_id))


def stop_sharing(user_id: str) -> None:
    """Trace none of this user's runs any more, including one in progress.

    Args:
        user_id: The raw id.
    """

    _sharing.discard(user_pseudonym(user_id))


def is_sharing(user_id: str) -> bool:
    """Whether this user's runs are traced.

    Args:
        user_id: The raw id.

    Returns:
        True if the user shares their chats.
    """

    return user_pseudonym(user_id) in _sharing


def _shared_span(span: ReadableSpan) -> bool:
    """Whether Langfuse may send this span: one it sends by default, of a sharing user.

    The SDK asks this when a span starts and again when it ends. Every span of
    a run carries its user's pseudonym, so the answer at the end stops a run
    whose user stopped sharing while it was running.
    """

    user = (span.attributes or {}).get(A.TRACE_USER_ID)
    return is_default_export_span(span) and user in _sharing


def build_client(
    *,
    span_exporter: SpanExporter | None = None,
    tracer_provider: TracerProvider | None = None,
) -> Langfuse:
    """Build the Langfuse client with JüNA's cleaning exporter.

    The client is built from ``Config`` explicitly rather than letting the SDK
    read its own environment variables: one place decides where traces go.
    Media upload is switched off before the client exists: the SDK would
    otherwise upload a pasted image to Langfuse's object store. Only spans of
    users who share their chats are sent (``_shared_span``).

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
        should_export_span=_shared_span,
    )


def start_langfuse(client: Langfuse | None = None) -> None:
    """Create the Langfuse client and hand core the per-run hook.

    Call before the app is built, so the very first run carries the handler.
    Without ``LANGFUSE_PSEUDONYM_KEY``, which only development allows, a key
    is made up for this process: user pseudonyms then change at every restart.

    Args:
        client: A ready client; None calls :func:`build_client`.
    """

    global _client, _pseudonym_key
    key = Config.LANGFUSE_PSEUDONYM_KEY
    if key:
        _pseudonym_key = key.encode()
    else:
        _pseudonym_key = secrets.token_bytes(32)
        logger.info("No LANGFUSE_PSEUDONYM_KEY: user pseudonyms in traces change when the server restarts")
    _client = client or build_client()
    configure_tracing(_run_tracing)


def _run_tracing(*, thread_id: str, user_id: str) -> RunTracing:
    """Give one invocation its own handler, session, user pseudonym and request id.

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

    A user who does not share their chats gets an empty ``RunTracing``: no
    handler, so no spans, and no ``on_finished``, so no scores.
    """

    pseudonym = user_pseudonym(user_id)
    if pseudonym not in _sharing:
        return RunTracing()
    handler = CallbackHandler(public_key=Config.LANGFUSE_PUBLIC_KEY)
    handler.run_inline = True
    metadata = {
        "langfuse_session_id": thread_id,
        "langfuse_user_id": pseudonym,
    }
    if (request_id := current_request_id()) is not None:
        metadata["juena_request_id"] = request_id
    return RunTracing(
        callbacks=(handler,),
        metadata=metadata,
        on_finished=partial(_record_outcome, handler, thread_id, pseudonym),
    )


def _record_outcome(handler: CallbackHandler, session: str, pseudonym: str, report: RunReport) -> None:
    """Attach how a run ended to its trace, as scores.

    Scores travel through Langfuse's ingestion API, not the span exporter, so
    they carry only what is set here: fixed names, the outcome, the operation,
    an error class and HTTP status, and a duration. A run that never reached
    the graph has no trace; its outcome is attached to the session instead.
    Nothing is written if the user stopped sharing while the run was going.

    Args:
        handler: The run's handler, which knows its trace.
        session: The run's session, the chat's thread id.
        pseudonym: The run's user, as Langfuse knows them.
        report: Core's report.
    """

    if _client is None or pseudonym not in _sharing:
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
