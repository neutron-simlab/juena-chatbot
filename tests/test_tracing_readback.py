"""What a real Langfuse stores for a JüNA run, read back through its API.

Opt-in. Point it at a disposable Langfuse v4 project:

    JUENA_LANGFUSE_READBACK_URL=http://127.0.0.1:<port>
    JUENA_LANGFUSE_READBACK_PUBLIC_KEY=pk-lf-...
    JUENA_LANGFUSE_READBACK_SECRET_KEY=sk-lf-...

One chat runs through core's real stream route and the real `start_langfuse()`.
The test then reads the trace's observations and scores back and checks what an
evaluator needs -- the question, the final answer, the tool's evidence, token
counts -- as structured fields, and that the planted keys, image and raw user id are not
stored anywhere in what the API returns.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any
from uuid import uuid4

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

import juena_core.tracing as core_tracing

import juena.server.tracing as langfuse_tracing
from juena.core.config import Config
from tests.test_tracing_privacy import KEY, OWNER, PNG, PROVIDER_KEYS, _Scripted, chat_app  # noqa: F401

URL = os.getenv("JUENA_LANGFUSE_READBACK_URL")
pytestmark = pytest.mark.skipif(
    not URL, reason="set JUENA_LANGFUSE_READBACK_URL and its keys to a disposable Langfuse project"
)
ANSWER = "The peak sits at 2.1 meV; see the plot."


async def _observations(api: httpx.AsyncClient, trace_id: str) -> list[dict[str, Any]]:
    """The trace's observations once Langfuse has processed the whole run."""

    params = {"traceId": trace_id, "fields": "core,basic,io,metadata,usage,trace_context", "limit": 100}
    for _ in range(120):
        data = (await api.get("/api/public/v2/observations", params=params)).json().get("data", [])
        root = [o for o in data if o.get("name") == "LangGraph" and o.get("output")]
        if root:
            keys = sorted({key for o in data for key in (o.get("metadata") or {})})
            if keys:  # metadata values are cut at 200 characters unless expanded
                params["expandMetadata"] = ",".join(keys)
                data = (await api.get("/api/public/v2/observations", params=params)).json()["data"]
            return data
        await asyncio.sleep(1)
    raise AssertionError(f"Langfuse stored no finished run for trace {trace_id}")



async def _scores(api: httpx.AsyncClient, trace_id: str) -> dict[str, Any]:
    """The trace's scores by name, once both run scores have arrived."""

    for _ in range(60):
        data = (await api.get("/api/public/v3/scores", params={"traceId": trace_id})).json().get("data", [])
        scores = {score["name"]: score["value"] for score in data}
        if {"outcome", "server_first_answer_seconds"} <= scores.keys():
            return scores
        await asyncio.sleep(1)
    raise AssertionError(f"Langfuse stored no run scores for trace {trace_id}")


@pytest.mark.asyncio
async def test_langfuse_stores_the_evidence_structured_and_nothing_removed(
    monkeypatch, chat_app  # noqa: F811 (the fixture imported above)
) -> None:
    public_key = os.environ["JUENA_LANGFUSE_READBACK_PUBLIC_KEY"]
    secret_key = os.environ["JUENA_LANGFUSE_READBACK_SECRET_KEY"]
    monkeypatch.setattr(Config, "LANGFUSE_PUBLIC_KEY", public_key)
    monkeypatch.setattr(Config, "LANGFUSE_SECRET_KEY", secret_key)
    monkeypatch.setattr(Config, "LANGFUSE_BASE_URL", URL)
    monkeypatch.setattr(Config, "LANGFUSE_PSEUDONYM_KEY", "a-pseudonym-key-of-at-least-32-characters")
    monkeypatch.setattr(Config, "JUENA_RELEASE", "release-readback")
    monkeypatch.setattr(Config, "ENVIRONMENT", "production")
    monkeypatch.setenv("LANGFUSE_MEDIA_UPLOAD_ENABLED", "true")
    monkeypatch.setattr(core_tracing, "_hook", None)
    monkeypatch.setattr(langfuse_tracing, "_client", None)
    monkeypatch.setattr(langfuse_tracing, "_pseudonym_key", None)
    langfuse_tracing.start_langfuse()
    client = langfuse_tracing._client
    handlers = []

    def recording(**ids: str) -> core_tracing.RunTracing:
        tracing = langfuse_tracing._run_tracing(**ids)
        handlers.append(tracing.callbacks[0])
        return tracing

    # In place of the hook start_langfuse() installed, to learn the trace id.
    monkeypatch.setattr(core_tracing, "_hook", recording)

    @tool
    def plot_detector(run: str) -> list[dict[str, Any]]:
        """Plot a detector run."""
        return [
            {"type": "text", "text": f"Peak at 2.1 meV in run {run} from /data/{OWNER}/runs"},
            {"type": "image", "base64": PNG, "mime_type": "image/png"},
        ]

    thread_id = str(uuid4())
    call = AIMessage(content="", tool_calls=[{"name": "plot_detector", "args": {"run": "77-b4c2"}, "id": "p1"}])
    answer = AIMessage(
        content=ANSWER, usage_metadata={"input_tokens": 1234, "output_tokens": 56, "total_tokens": 1290}
    )
    graph = create_agent(
        _Scripted(responses=[call, answer]), tools=[plot_detector], checkpointer=InMemorySaver()
    )
    try:
        async with chat_app(graph) as api:
            response = await api.post(
                "/juena/stream",
                json={"thread_id": thread_id, "message": f"Plot run 77-b4c2. Keys: {KEY} {' '.join(PROVIDER_KEYS)}"},
            )
        client.flush()
    finally:
        client.shutdown()
    assert ANSWER in response.text
    [handler] = handlers
    async with httpx.AsyncClient(base_url=URL, auth=(public_key, secret_key), timeout=30) as api:
        observations = await _observations(api, handler.last_trace_id)

    stored = json.dumps(observations)
    for secret in (KEY, *PROVIDER_KEYS, PNG, str(OWNER)):
        assert secret not in stored, f"Langfuse stored {secret!r}"
    by_name = {o["name"]: o for o in observations}
    # Who and which conversation: the user as a pseudonym, the chat by its real id.
    user = langfuse_tracing.user_pseudonym(str(OWNER))
    assert {o["userId"] for o in observations} == {user}
    assert {o["sessionId"] for o in observations} == {thread_id}
    assert {o["release"] for o in observations} == {"release-readback"}
    # The question, with the keys masked, where an evaluator reads it.
    question = json.loads(by_name["LangGraph"]["input"])["messages"][0]
    assert question["content"].startswith("Plot run 77-b4c2. Keys: sk-[REDACTED] tvly-[REDACTED]")
    # The final answer and its token counts, still structured.
    final = json.loads(by_name["LangGraph"]["output"])["messages"][-1]
    assert final["content"] == ANSWER
    assert final["usage_metadata"] == {"input_tokens": 1234, "output_tokens": 56, "total_tokens": 1290}
    usage = [o["usageDetails"] for o in observations if o["type"] == "GENERATION" and o["usageDetails"]]
    assert usage == [{"input": 1234, "output": 56, "total": 1290}]
    # The tool's evidence, with the figure's bytes gone and the user pseudonymized.
    text, image = json.loads(by_name["plot_detector"]["output"])["content"]
    assert text["text"] == f"Peak at 2.1 meV in run 77-b4c2 from /data/{user}/runs"
    assert image["base64"] == langfuse_tracing.IMAGE_REMOVED
    # How the run ended, as scores on the trace.
    async with httpx.AsyncClient(base_url=URL, auth=(public_key, secret_key), timeout=30) as api:
        scores = await _scores(api, handler.last_trace_id)
    assert scores["outcome"] == "completed"
    assert scores["server_first_answer_seconds"] > 0
