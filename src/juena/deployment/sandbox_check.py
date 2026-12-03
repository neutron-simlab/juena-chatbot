"""Exercise the application provider and downloadable TIFF results on a disposable thread."""

import argparse
import asyncio
import hashlib
from io import BytesIO
import json
import shlex
from uuid import uuid4

from PIL import Image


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
    from juena_core.sandbox.selection import snapshot
    from juena_core.server.run_control import RunControl

    user, thread = f"smoke-{uuid4()}", str(uuid4())
    control = RunControl(user_id=user, thread_id=thread)
    files = get_filesystem().for_thread(user, thread)
    store = get_artifact_store()
    selected = []
    with files.guard():
        files.ensure()
        for index, value in enumerate((7, 12, 55)):
            buffer = BytesIO()
            Image.new("L", (3, 2), value).save(buffer, "TIFF")
            path = f"/workspace/uploads/frame-{index}.tif"
            files.store.put(files.workspace_id, path, buffer.getvalue(), create=True)
            selected.append(path)
    revisions = snapshot(files, [], selected[:2])
    run = OpenSandboxRun(control, files, revisions)
    control.analysis_run = run
    script = """
import json, os, socket, sys
from pathlib import Path
paths = sys.argv[1:3]
assert all(os.statvfs(p).f_flag & os.ST_RDONLY for p in paths)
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
        print("OpenSandbox TIFF comparison passed: selected read-only files, isolated execution, "
              "mean difference 5, three downloaded artifacts, source hashes preserved.")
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
