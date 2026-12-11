"""Exercise TIFF analysis and the software specialist's Write and Run tools."""

import argparse
import asyncio
import hashlib
from io import BytesIO
import json
import shlex
from uuid import UUID, uuid4

from PIL import Image


async def check_plot(context, store):
    """Write and execute through the real file tools and fetch both HTTP artifacts."""
    import httpx
    from deepagents.middleware.filesystem import FilesystemMiddleware
    from fastapi import FastAPI
    from langchain_core.messages import AIMessage
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    from juena_core.sandbox.runtime import build_sandbox_backend
    from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext
    from juena_core.server.api.endpoints import build_api_router
    from juena_core.server.identity import Principal

    backend = build_sandbox_backend(repo_cache_root=None, skills_dir=None, has_skills=False)
    tools = FilesystemMiddleware(backend=backend).tools
    graph = StateGraph(MessagesState, context_schema=RuntimeModelContext)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    agent = graph.compile()

    path = "/workspace/outputs/sine_wave_plot.py"
    script = """from math import sin
from pathlib import Path
from stat import S_IMODE
import matplotlib.pyplot as plt

assert S_IMODE(Path(__file__).stat().st_mode) == 0o600
x = [i / 20 for i in range(126)]
plt.plot(x, [sin(t) for t in x])
plt.savefig(Path(__file__).with_suffix('.png'))
"""
    for name, args in (
        ("write_file", {"file_path": path, "content": script}),
        ("execute", {"command": shlex.join(["python", path])}),
    ):
        request = AIMessage(content="", tool_calls=[{"id": name, "name": name, "args": args}])
        state = await agent.ainvoke({"messages": [request]}, context=context)
        result = state["messages"][-1]
        if result.status != "success":
            raise RuntimeError(f"Plot {name} failed: {result.content}")
        if name == "execute" and (result.artifact or {}).get("exit_code") != 0:
            raise RuntimeError(f"Plot {name} failed: {result.content}")

    # Exercise the normal owner-scoped HTTP handler inside the smoke process.
    # The disposable identity and router are never installed on the serving API.
    async def owner():
        return Principal(id=UUID(context.user_id), issuer="smoke", subject="smoke", email=None, display_name=None)

    router = FastAPI()
    router.include_router(build_api_router(owner))
    downloads = {}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=router), base_url="http://smoke") as client:
        for ref in store.claim_for_message(context.user_id, context.thread_id):
            response = await client.get(f"/artifacts/{ref['artifact_id']}")
            response.raise_for_status()
            downloads[ref["filename"]] = response.content
    if set(downloads) != {"sine_wave_plot.py", "sine_wave_plot.png"}:
        raise RuntimeError("Plot artifacts did not include the original script and PNG")
    if downloads["sine_wave_plot.py"] != script.encode():
        raise RuntimeError("Downloaded plot script differed from the script written by the specialist")
    with Image.open(BytesIO(downloads["sine_wave_plot.png"])) as png:
        png.load()
        if png.format != "PNG" or all(lo == hi for lo, hi in png.convert("RGB").getextrema()):
            raise RuntimeError("Expected a non-empty PNG plot")
    print("OpenSandbox Write and Run passed: script mode 0600, exit code 0, script and PNG downloaded and decoded.")


async def check_analysis():
    from langchain_core.messages import AIMessage
    from langgraph.graph import END, START, StateGraph
    from langgraph.prebuilt import ToolNode

    from juena.tools.detector import analyze_tiff
    from juena_core.agents.specialist_outcome import SpecialistOutcomeState
    from juena_core.artifacts import get_artifact_store
    from juena_core.filesystem.service import get_filesystem
    from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext
    from juena_core.sandbox.opensandbox_backend import OpenSandboxBackend
    from juena_core.sandbox.opensandbox_run import OpenSandboxRun
    from juena_core.sandbox.selection import analysis_inputs, mention_for
    from juena_core.server.run_control import RunControl

    user, thread = str(uuid4()), str(uuid4())
    control = RunControl(user_id=user, thread_id=thread)
    files = get_filesystem().for_thread(user, thread)
    store = get_artifact_store()
    # Two uploads, and a third file outside the uploads folder that the
    # message does not name, so it must stay out of the sandbox.
    selected = ["/workspace/uploads/frame-0.tif", "/workspace/uploads/frame-1.tif", "/workspace/notes/frame-2.tif"]
    revisions = {}
    with files.guard():
        files.ensure()
        for path, value in zip(selected, (7, 12, 55)):
            buffer = BytesIO()
            Image.new("L", (3, 2), value).save(buffer, "TIFF")
            files.store.put(files.workspace_id, path, buffer.getvalue(), create=True)
            revisions[path] = hashlib.sha256(buffer.getvalue()).hexdigest()
    del revisions[selected[2]]
    with files.guard(shared=True):
        plan = analysis_inputs(files, " and ".join(mention_for(path) for path in selected[:2]))
    assert plan.named == selected[:2]
    run = OpenSandboxRun(control, files, plan.inputs())
    control.analysis_run = run
    script = """
import json, os, socket, sys
from pathlib import Path
paths = sys.argv[1:3]
assert all(os.statvfs(p).f_flag & os.ST_RDONLY for p in [*paths, '/workspace/uploads'])
try:
    open('/workspace/uploads/written.txt', 'w')
    raise SystemExit('the uploads folder is writable')
except OSError:
    pass
assert not Path(sys.argv[3]).exists()
assert os.getuid() != 0 and not Path('/var/run/docker.sock').exists()
assert not os.getenv('DATABASE_URL') and not os.getenv('OPENSANDBOX_API_KEY')
with socket.socket() as sock:
    sock.settimeout(1)
    assert sock.connect_ex(('1.1.1.1', 443)) != 0

"""
    try:
        probe = await asyncio.to_thread(OpenSandboxBackend(run).execute, shlex.join(["python", "-c", script, *selected]))
        if probe.exit_code != 0:
            raise RuntimeError(f"OpenSandbox isolation check failed: {probe.output}")
        # Invoke the same typed LangGraph tool the software specialist receives.
        # Its runtime resolves the foreground environment already used by the probe.
        graph = StateGraph(SpecialistOutcomeState, context_schema=RuntimeModelContext)
        graph.add_node("tools", ToolNode([analyze_tiff]))
        graph.add_edge(START, "tools")
        graph.add_edge("tools", END)
        request = AIMessage(content="", tool_calls=[{
            "name": "analyze_tiff", "id": "compare", "args": {"operation": "compare", "paths": selected[:2]},
        }])
        context = RuntimeModelContext(provider="smoke", model="smoke", thread_id=thread, user_id=user,
                                      run_id=control.id, control=control)
        state = await graph.compile().ainvoke({"messages": [request]}, context=context)
        if state["messages"][-1].status != "success":
            raise RuntimeError(f"Typed TIFF tool failed: {state['messages'][-1].content}")
        event, = state["execution_events"]
        assert event["exit_code"] == 0 and event["graph_run_id"] == control.id
        outputs = {ref["filename"]: store.get(user, ref["artifact_id"])[1]
                   for ref in store.claim_for_message(user, thread)}
        assert set(outputs) == {"preview.png", "report.json", "reproduce.py"}
        with Image.open(BytesIO(outputs["preview.png"])) as png:
            png.verify()
        report = json.loads(outputs["report.json"])
        assert report["difference"]["statistics"]["mean"] == 5
        assert all(revision.encode() in outputs["reproduce.py"] for revision in revisions.values())
        with files.guard(shared=True):
            assert all(hashlib.sha256(files.read(path, {})).hexdigest() == rev for path, rev in revisions.items())
            for path in report["outputs"].values():
                assert files.read(path, {}) == outputs[path.rsplit("/", 1)[1]]
        print("OpenSandbox TIFF comparison passed: read-only uploads folder, unnamed files absent, isolated "
              "execution, mean difference 5, three downloaded artifacts, source hashes preserved.")
        await check_plot(context, store)
    finally:
        await asyncio.to_thread(run.close)
        store.delete_thread(user, thread)
        with files.guard():
            files.store.delete(files.workspace_id, files.tenant_id)


if __name__ == "__main__":
    from juena.core.config import global_config
    if not global_config.SANDBOX_ENABLED:
        raise SystemExit("OpenSandbox is disabled in this API.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Create the admission table for first-install preflight")
    if parser.parse_args().prepare:
        from sqlalchemy import create_engine
        from juena_core.sandbox.jobs import database_url
        from juena_core.sandbox.session_model import OpenSandboxRun
        url = database_url(global_config.DATABASE_URL).replace("postgresql://", "postgresql+psycopg://", 1)
        engine = create_engine(url)
        try:
            OpenSandboxRun.__table__.create(engine, checkfirst=True)
        finally:
            engine.dispose()
    asyncio.run(check_analysis())
