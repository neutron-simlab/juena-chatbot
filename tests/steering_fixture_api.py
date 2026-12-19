"""In-memory API fixture for browser acceptance; never uses provider credentials."""
import asyncio
import io
import re
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import uvicorn
from PIL import Image
from fastapi import FastAPI
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import ToolRuntime
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from deepagents.backends import StateBackend
from deepagents.middleware.subagents import SubAgentMiddleware

from juena_core.agents.specialist_outcome import ArtifactMessageMiddleware, _identity
from juena_core.agents.steering import SteeringMiddleware
from juena_core.agents.ask_user import build_ask_user_tool
from juena_core.artifacts import ArtifactStore, get_artifact_store, set_artifact_store_for_tests
from juena_core.server.api import endpoints
from juena_core.server.database.connection import get_db_session
from juena_core.sandbox.approvals import SandboxResumeInput, register_sandbox_interrupt


def start_fixture_api(port=19622, research_seconds=5):
    """Serve the fixture until the process ends.

    The words "slow", "ask", "approval", "plot", "specialists" and "fail" in a
    message choose what the stand-in model does.

    Args:
        port: Local port to listen on.
        research_seconds: How long the research step takes.

    Returns:
        The running server; its ``checkpointer`` holds the conversations.
    """
    @tool
    async def search(delay: int) -> str:
        """A deliberately slow, deterministic research step."""
        await asyncio.sleep(delay)
        return "Fixture evidence"

    @tool
    def execute(command: str) -> str:
        """Return a fixture result after approval; never execute a command."""
        return "Fixture command result"

    @tool
    def plot(runtime: ToolRuntime) -> str:
        """Deliver a small image, as a finished analysis would."""
        image = io.BytesIO()
        Image.new("RGB", (4, 3), "white").save(image, "PNG")
        user_id, thread_id = _identity(runtime)
        get_artifact_store().register_artifact(
            user_id=user_id, thread_id=thread_id, run_id=None, filename="fit.png",
            content=image.getvalue(), caption="Fit", workspace_path="/workspace/outputs/fit.png",
        )
        return "Saved the plot"

    class Model(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            from langchain_core.outputs import ChatGeneration, ChatResult
            last_user = next(m for m in reversed(messages) if isinstance(m, HumanMessage) and not m.additional_kwargs.get("steering"))
            after = messages[messages.index(last_user)+1:]
            results = [m.tool_call_id for m in after if isinstance(m, ToolMessage)]
            if "fail" in last_user.content:
                raise RuntimeError("The stand-in model was told to fail")
            if not results and "specialists" in last_user.content:
                answer = AIMessage(content="", tool_calls=[
                    {"name":"task","args":{"subagent_type":"neutron-research-specialist","description":"papers"},"id":"fixture-neutron"},
                    {"name":"task","args":{"subagent_type":"software-specialist","description":"fit"},"id":"fixture-software"},
                ])
            elif not results:
                call = {"name":"search","args":{"delay":600 if "slow" in last_user.content else research_seconds},"id":"fixture-search"}
                if "plot" in last_user.content:
                    call = {"name":"plot","args":{},"id":"fixture-plot"}
                answer = AIMessage(content="", tool_calls=[call])
            elif "ask" in last_user.content and "fixture-question" not in results:
                call = {"name":"ask_user","args":{"question":"Which fixture scope?","options":["FAIR","NeXus"]},"id":"fixture-question"}
                answer = AIMessage(content="", tool_calls=[call])
            elif "approval" in last_user.content and "fixture-command" not in results:
                call = {"name":"execute","args":{"command":"printf fixture"},"id":"fixture-command"}
                answer = AIMessage(content="", tool_calls=[call])
            else:
                correction = next((m.content for m in reversed(after) if isinstance(m, HumanMessage)), "original scope")
                answer = AIMessage(content=f"Fixture answer: {correction}")
            return ChatResult(generations=[ChatGeneration(message=answer)])

        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            """Send an answer word by word, as the real models do."""
            answer = self._generate(messages).generations[0].message
            for word in re.findall(r"\S+\s*", answer.content) or [""]:
                yield ChatGenerationChunk(message=AIMessageChunk(content=word, tool_calls=answer.tool_calls))

    class Specialist(Model):
        """Takes one research step, then reports, so two can work at once.

        The "fit" job first calls the tool with a wrong argument, as a real
        model sometimes does, so one specialist has a failed step.
        """

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            from langchain_core.outputs import ChatGeneration, ChatResult
            job = next(m for m in messages if isinstance(m, HumanMessage)).content
            done = sum(isinstance(m, ToolMessage) for m in messages)
            if job == "fit" and not done:
                answer = AIMessage(content="", tool_calls=[{"name":"search","args":{"delay":"soon"},"id":"fixture-fit-wrong"}])
            elif done < (2 if job == "fit" else 1):
                answer = AIMessage(content="", tool_calls=[{"name":"search","args":{"delay":research_seconds},"id":f"fixture-{job}"}])
            else:
                answer = AIMessage(content="Fixture report")
            return ChatResult(generations=[ChatGeneration(message=answer)])

    specialists = [
        {"name": name, "description": "A fixture specialist.",
         "runnable": create_agent(Specialist(responses=[AIMessage(content="unused")]), tools=[search])}
        for name in ("neutron-research-specialist", "software-specialist")
    ]
    checkpointer = InMemorySaver()
    graph = create_agent(
        Model(responses=[AIMessage(content="unused")]),
        tools=[search, execute, plot, build_ask_user_tool("fixture")],
        middleware=[SteeringMiddleware("supervisor"), HumanInTheLoopMiddleware(interrupt_on={"execute": True}), ArtifactMessageMiddleware(),
                    SubAgentMiddleware(backend=StateBackend(), subagents=specialists)],
        checkpointer=checkpointer,
    )

    async def agent(*args, **kwargs):
        return graph

    async def owned(session, user_id, thread_id, agent_id=None, **kwargs):
        return SimpleNamespace(thread_id=thread_id, updated_at=None)

    async def prepare(*args, **kwargs):
        return None

    class Session:
        async def commit(self):
            pass

    async def session():
        yield Session()

    async def principal():
        return SimpleNamespace(id=UUID(int=1))

    endpoints.get_agent = agent
    endpoints.ensure_owned_chat = owned
    endpoints.get_owned_chat = owned
    endpoints.prepare_code_chat_turn_inputs = prepare
    root = Path(tempfile.mkdtemp(prefix="juena-steering-browser-"))
    set_artifact_store_for_tests(ArtifactStore(root / "artifacts", root / "audit.jsonl"))
    app = FastAPI()
    app.dependency_overrides[get_db_session] = session
    register_sandbox_interrupt()
    app.include_router(endpoints.build_api_router(principal, run_controls=True, resume_input=SandboxResumeInput))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    deadline = time.monotonic() + 5
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("Fixture API did not start")
        time.sleep(0.02)
    server.checkpointer = checkpointer
    return server

