"""Typed SANS operations. Numerical code runs only in the run-owned sandbox."""

import json
import shlex
from typing import Annotated, Literal

from juena_core.runtime_context import _context_value
from juena_core.sandbox.evidence import capture_sandbox_execution
from juena_core.sandbox.runtime import runtime_sandbox_backend, sandbox_enabled
from juena_core.sandbox.selection import selected_path
from juena_core.schema.interrupts import ExecutionEvidence
from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from pydantic import Field, FiniteFloat, Strict

Numbers = Annotated[list[Annotated[FiniteFloat, Strict()]], Field(min_length=2, max_length=4)]


async def _run(runtime, operation, paths, **settings):
    def error(reason):
        return ToolMessage(content=reason, tool_call_id=runtime.tool_call_id, status="error")

    if not sandbox_enabled():
        return error("Sandbox execution is disabled.")
    run_id = _context_value(runtime.context, "run_id")
    if not run_id:
        raise RuntimeError("SANS analysis requires an authenticated graph run_id")
    try:
        for path in paths:
            if not selected_path(path).lower().endswith(".csv"):
                return error("Use a staged CSV with q,I,sigma columns.")
    except ValueError as exc:
        return error(str(exc))
    if len(set(paths)) != len(paths):
        return error("Supply each curve only once.")
    if settings.get("shared_rg") and (settings["model"] != "guinier" or len(paths) < 2):
        return error("Shared Rg requires at least two Guinier curves.")
    payload = {"operation": operation, "paths": paths, **settings}
    # Keep writable workspace modules off the import path of the fixed worker.
    command = shlex.join(["python", "-P", "-m", "analysis.sans", json.dumps(payload, allow_nan=False)])
    with capture_sandbox_execution(run_id) as events:
        result = await runtime_sandbox_backend().aexecute(command)
    if not events:
        events.append(
            ExecutionEvidence(graph_run_id=run_id, command=command, status="tool_error", exit_code=None)
        )
    message = ToolMessage(
        content=result.output,
        tool_call_id=runtime.tool_call_id,
        status="success" if events[-1].succeeded else "error",
    )
    return Command(
        update={
            "messages": [message],
            "execution_events": [event.model_dump(mode="json") for event in events],
        }
    )


@tool
async def inspect_data(path: str, runtime: ToolRuntime[RuntimeModelContext]) -> Command | ToolMessage:
    """Check a staged q,I,sigma CSV for finite rows, ranges and nonpositive errors. No fit."""
    return await _run(runtime, "inspect", [path])


@tool
async def plot_data(path: str, runtime: ToolRuntime[RuntimeModelContext]) -> Command | ToolMessage:
    """Plot q,I,sigma with absolute error bars. Returns a PNG and ranges. Fits already include plots."""
    return await _run(runtime, "plot", [path])


@tool
async def fit_data(
    paths: Annotated[list[str], Field(min_length=1, max_length=3)],
    model: Literal["guinier", "sphere"],
    start: Numbers,
    lower: Numbers,
    upper: Numbers,
    runtime: ToolRuntime[RuntimeModelContext],
    shared_rg: bool = False,
) -> Command | ToolMessage:
    """Run weighted Guinier or polydisperse sphere fits on one to three staged q,I,sigma CSVs.

    For parallel independent fits pass all paths together with one set of starts and bounds.
    Each fit delivers a standalone script, JSON and residual PNG. Use shared_rg only for one
    joint Guinier fit with one I0 per path followed by one common Rg. Use absolute paths.
    """
    return await _run(
        runtime, "fit", paths, model=model, start=start, lower=lower, upper=upper, shared_rg=shared_rg
    )
