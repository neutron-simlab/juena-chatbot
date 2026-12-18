"""One foreground specialist owns parallel source lookups and sandbox analysis."""

import asyncio
import json
import shlex
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from deepagents.backends.protocol import ExecuteResponse
from deepagents.backends.sandbox import BaseSandbox
from deepagents.middleware.filesystem import FilesystemMiddleware
from juena_core.sandbox.evidence import record_sandbox_execution
from juena_core.sandbox.middleware import SandboxExecutionMiddleware
from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import get_runtime
from openai import APIConnectionError

from juena.agents.juena_agent import OneSoftwareTask
from juena.agents.specialists.software.agent import build_software_prompt
from juena.agents.specialists.software.kept_scripts import keep_scripts
from juena.tools import sans
from juena.tools.source_research import build_source_tools


class Specialist(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, key, **args):
    return {"name": name, "id": key, "args": args}


@pytest.mark.asyncio
async def test_supervisor_merges_only_simultaneous_software_calls():
    objectives = []

    @tool
    def task(subagent_type: str, description: str) -> str:
        """Record one delegated objective."""
        objectives.append((subagent_type, description))
        return "Done"

    def delegate(key, text, owner="software-specialist"):
        return call("task", key, subagent_type=owner, description=text)

    batch = [delegate("a", "first file"), delegate("b", "science", "neutron"), delegate("c", "second file")]
    model = Specialist(
        responses=[
            AIMessage(content="", tool_calls=batch),
            AIMessage(content="", tool_calls=[delegate("d", "follow-up")]),
            AIMessage(content="Reviewed"),
        ]
    )
    graph = create_agent(model=model, tools=[task], middleware=[OneSoftwareTask()])
    messages = []
    async for step in graph.astream({"messages": [("user", "Run both fits.")]}, stream_mode="updates"):
        for update in step.values():
            messages.extend(update.get("messages", []))
    software = [text for owner, text in objectives if owner == "software-specialist"]
    assert len(software) == 2 and "first file" in software[0] and "second file" in software[0]
    assert ("neutron", "science") in objectives and software[1] == "follow-up"
    assert [c["id"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls] == ["a", "b", "d"]
    assert {m.tool_call_id for m in messages if isinstance(m, ToolMessage)} == {"a", "b", "d"}


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()

    git("init", "--quiet")
    module = tmp_path / "lib.py"
    module.write_text("def calculate(q):\n    return q * 2\n")
    (tmp_path / "job.py").write_text(
        "from .lib import calculate as run\nclass Job:\n    def step(self, q):\n        return run(q)\n"
    )
    (tmp_path / "shadow.py").write_text(
        "from .lib import calculate as run\ndef shadow(run):\n    return run(1)\n"
    )
    (tmp_path / "link.py").symlink_to(module)
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "Indexed")
    rev = git("rev-parse", "HEAD")
    module.write_text("def changed(): pass\n")
    manager = SimpleNamespace(
        repo_ids=["sample"], has_local_root=lambda _: True, local_root=lambda _: tmp_path
    )
    index = SimpleNamespace(
        indexed_revisions=lambda: {"sample": rev},
        search=lambda repo, query, n_results, chunk_kinds: [{"file_path": "lib.py"}],
    )
    return manager, index, rev


@pytest.mark.asyncio
async def test_review_uses_indexed_revision_and_rejects_ambiguous_evidence(repo):
    manager, index, rev = repo
    selector = SimpleNamespace(ainvoke=AsyncMock(return_value=AIMessage(content="0")))
    definition, link = build_source_tools(manager, index, selector)
    query = {"repo": "sample", "query": "Job.step calls what?"}
    index.search = lambda *a, **kw: [{"file_path": p} for p in ("job.py", "shadow.py")]
    result = json.loads(await link.ainvoke(query))
    assert (result["caller_path"], result["import_line"], result["call_line"]) == (
        "/repos/sample/job.py",
        1,
        4,
    )
    assert (result["path"], result["start_line"], result["symbol"]) == (
        "/repos/sample/lib.py",
        1,
        "calculate",
    )
    assert result["revision"] == rev
    assert "No matching" in await link.ainvoke(dict(query, query="shadow calls what?"))
    index.search = lambda *a, **kw: [{"file_path": p} for p in ("../lib.py", "/lib.py", "link.py")]
    assert "No matching" in await definition.ainvoke(dict(query, query="doubling"))
    assert "configured" in await definition.ainvoke(dict(query, repo="unknown"))
    assert selector.ainvoke.await_count == 1
    index.search = lambda *a, **kw: [{"file_path": "lib.py"}]
    selector.ainvoke.return_value = AIMessage(content="made up answer")
    assert "No matching" in await definition.ainvoke(query)
    index.indexed_revisions = lambda: {"sample": "main"}
    assert "No matching" in await definition.ainvoke(query)
    assert selector.ainvoke.await_count == 2


@pytest.mark.asyncio
async def test_unreachable_selector_points_to_ordinary_retrieval(repo):
    manager, index, rev = repo
    down = APIConnectionError(request=httpx.Request("POST", "https://selector.invalid/v1/chat/completions"))
    selector = SimpleNamespace(ainvoke=AsyncMock(side_effect=down))
    definition, _ = build_source_tools(manager, index, selector)
    assert "unavailable" in await definition.ainvoke({"repo": "sample", "query": "calculate"})


@pytest.mark.asyncio
async def test_names_in_the_question_find_their_files_when_search_misses_them(repo):
    manager, index, rev = repo
    selector = SimpleNamespace(ainvoke=AsyncMock(return_value=AIMessage(content="0")))
    definition, link = build_source_tools(manager, index, selector)
    # Meaning-based search ranked only a data file; the spelled-out names still lead to the code.
    index.search = lambda *a, **kw: [{"file_path": "data.txt"}]
    found = json.loads(await link.ainvoke({"repo": "sample", "query": "Job.step"}))
    assert (found["caller_path"], found["symbol"], found["revision"]) == ("/repos/sample/job.py", "calculate", rev)
    found = json.loads(await definition.ainvoke({"repo": "sample", "query": "calculate"}))
    assert (found["path"], found["start_line"]) == ("/repos/sample/lib.py", 1)
    # `changed` was written after the indexed commit, so it is not evidence.
    assert "No matching" in await definition.ainvoke({"repo": "sample", "query": "changed"})


@pytest.mark.asyncio
async def test_source_and_inspection_overlap_before_fit_and_can_be_recalled(repo, monkeypatch):
    manager, index, rev = repo
    searching, inspecting = asyncio.Event(), asyncio.Event()
    calls = []

    async def select(messages, **kwargs):
        # The provider resolves the active user's key from runtime context.
        assert get_runtime().context.user_id == "user"
        assert kwargs["config"]["tags"] == ["nostream"]
        assert rev in messages[-1][1]
        searching.set()
        await inspecting.wait()
        return AIMessage(content="0")

    class Backend:
        async def aexecute(self, command):
            argv = shlex.split(command)
            assert argv[:4] == ["python", "-P", "-m", "analysis.sans"] and len(argv) == 5
            request = json.loads(argv[-1])
            calls.append(request["operation"])
            assert request["paths"] == [path]
            if calls == ["inspect"]:
                inspecting.set()
                await searching.wait()
            record_sandbox_execution(command=command, status="completed", exit_code=0)
            return ExecuteResponse(output="ok", exit_code=0)

    monkeypatch.setattr(sans, "sandbox_enabled", lambda: True)
    monkeypatch.setattr(sans, "runtime_sandbox_backend", Backend)
    path = "/workspace/uploads/sample's $(touch bad).csv"
    tools = build_source_tools(manager, index, SimpleNamespace(ainvoke=select))
    first = call("research_repository", "a", repo="sample", query="calculate")
    inspect = call("inspect_data", "b", path=path)
    fit = call("fit_data", "c", paths=[path], model="guinier", start=[40, 25], lower=[0, 5], upper=[150, 60])
    again = call("research_repository", "d", repo="unknown", query="calculate")
    model = Specialist(
        responses=[
            AIMessage(content="", tool_calls=[first, inspect]),
            AIMessage(content="", tool_calls=[fit, again]),
            AIMessage(content="Reviewed"),
        ]
    )
    graph = create_agent(
        model=model,
        tools=[*tools, sans.inspect_data, sans.fit_data],
        middleware=[SandboxExecutionMiddleware()],
        context_schema=RuntimeModelContext,
        checkpointer=InMemorySaver(),
    )
    context = RuntimeModelContext(
        provider="blablador", model="fake", run_id="run", thread_id="thread", user_id="user"
    )
    async with asyncio.timeout(10):
        state = await graph.ainvoke(
            {"messages": [("user", "Inspect before fitting.")]},
            {"configurable": {"thread_id": "thread"}},
            context=context,
        )
    messages = {m.tool_call_id: m for m in state["messages"] if isinstance(m, ToolMessage)}
    assert json.loads(messages["a"].text)["symbol"] == "calculate"
    assert "configured" in messages["d"].text
    assert calls == ["inspect", "fit"]
    snapshot = await graph.aget_state({"configurable": {"thread_id": "thread"}})
    assert [e["graph_run_id"] for e in snapshot.values["execution_events"]] == ["run", "run"]
    assert messages["c"].status == "success"
    assert messages["c"].name == "fit_data"


class LocalSandbox(BaseSandbox):
    """Runs commands with bash in a temporary folder that stands in for `/workspace`."""

    def __init__(self, root):
        self.root = root

    @property
    def id(self):
        return "local"

    def execute(self, command, *, timeout=None):
        done = subprocess.run(
            ["bash", "-c", command.replace("/workspace", str(self.root))],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )
        status = "completed" if done.returncode == 0 else "failed"
        record_sandbox_execution(command=command, status=status, exit_code=done.returncode)
        output = (done.stdout + done.stderr).replace(str(self.root), "/workspace")
        return ExecuteResponse(output=output, exit_code=done.returncode)

    def upload_files(self, files):
        raise NotImplementedError

    def download_files(self, paths):
        raise NotImplementedError


@pytest.mark.asyncio
async def test_scripts_a_successful_command_ran_are_kept(tmp_path):
    root = tmp_path / "workspace"
    for name, text in {
        ".scratch/fit.py": "print('fitted')\n",
        ".scratch/fail.py": "raise SystemExit(1)\n",
        "tools/prep.sh": "echo prepared\n",
        "outputs/result.py": "saved already\n",
        "uploads/mine.py": "the scientist's own\n",
    }.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    (tmp_path / "secret.py").write_text("outside")
    (root / ".scratch/link.py").symlink_to(tmp_path / "secret.py")
    python = sys.executable
    ran = call(
        "execute",
        "ran",
        command=f"cd /workspace && {python} .scratch/fit.py && sh tools/prep.sh;"
        " cat .scratch/link.py outputs/result.py uploads/mine.py; echo .scratch/missing.py",
    )
    failed = call("execute", "failed", command=f"{python} /workspace/.scratch/fail.py")
    backend = LocalSandbox(root)
    graph = create_agent(
        model=Specialist(
            responses=[AIMessage("", tool_calls=[ran]), AIMessage("", tool_calls=[failed]), AIMessage("Done")]
        ),
        middleware=[keep_scripts(backend), SandboxExecutionMiddleware(), FilesystemMiddleware(backend=backend)],
        context_schema=RuntimeModelContext,
        checkpointer=InMemorySaver(),
    )
    context = RuntimeModelContext(provider="blablador", model="fake", run_id="run", thread_id="t", user_id="u")
    state = await graph.ainvoke(
        {"messages": [("user", "Fit it.")]}, {"configurable": {"thread_id": "t"}}, context=context
    )
    kept = sorted(str(p.relative_to(root / "outputs/scripts")) for p in (root / "outputs/scripts").rglob("*"))
    assert kept == ["fit.py", "tools", "tools/prep.sh"]
    assert (root / "outputs/scripts/fit.py").read_text() == "print('fitted')\n"
    messages = {m.tool_call_id: m for m in state["messages"] if isinstance(m, ToolMessage)}
    assert "fitted" in messages["ran"].text
    assert "/workspace/.scratch/fit.py, /workspace/tools/prep.sh. Do not copy" in messages["ran"].text
    assert messages["failed"].status == "error" and "kept" not in messages["failed"].text
    # The copy is the application's own step, not a second execution of the scientist's analysis.
    snapshot = await graph.aget_state({"configurable": {"thread_id": "t"}})
    assert [e["exit_code"] for e in snapshot.values["execution_events"]] == [0, 1]


def test_unattended_prompt_does_not_offer_foreground_workers(monkeypatch):
    monkeypatch.setattr("juena.agents.specialists.software.agent.sandbox_enabled", lambda: True)
    prompt = build_software_prompt(has_repo_research=True, has_context7=False, unattended=True)
    assert "fit_data" not in prompt and "research_repository" not in prompt
    assert "Sandboxed execution is unavailable" in prompt
