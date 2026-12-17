"""How JüNA's own tools read in the activity log.

Core describes the tools it installs (files, `execute`, `task`, `ask_user`);
these are the ones this deployment adds. A tool missing here still shows, as
its name and first argument. See `juena_core.server.streaming.tool_labels`.
"""

from typing import Any

from juena_core.server.streaming.tool_labels import (
    DEFAULT_TOOL_LABELS,
    ToolLabel,
    code,
    describe,
    quote,
    short,
)

from juena.agents.levels import PHYSICS_ONLY, SINGLE_SOURCE


def _repo(args: dict[str, Any]) -> str:
    # "all" is the repo id `search_code_semantic` takes for every repository.
    repo_id = short(args.get("repo_id"))
    return "all repositories" if repo_id.lower() in {"", "all"} else code(repo_id)


def _specialist(args: dict[str, Any]) -> str:
    return short(args.get("specialist") or "specialist").replace("-", " ")


def _report(args: dict[str, Any]) -> str:
    # The answer a specialist ends with. ToolStrategy(SpecialistReport) turns it
    # into a tool call named after the class.
    return {
        "blocked": "Report that the work is blocked",
        "failed": "Report that the work failed",
    }.get(args.get("status"), "Report the findings")


def _task(args: dict[str, Any]) -> str:
    # A leading tag only sets how much web the specialist gets.
    objective = str(args.get("description") or "").lstrip()
    for tag in (PHYSICS_ONLY, SINGLE_SOURCE):
        objective = objective.removeprefix(tag)
    return DEFAULT_TOOL_LABELS["task"]({**args, "description": objective})


JUENA_TOOL_LABELS: dict[str, ToolLabel] = {
    "task": _task,
    "research_repository": lambda args: f"Locate a Python definition in {code(args.get('repo'))}",
    "verify_call": lambda args: f"Trace a Python call in {code(args.get('repo'))}",
    "inspect_data": lambda args: "Check curve data and uncertainties",
    "plot_data": lambda args: "Plot the curve with error bars",
    "fit_data": lambda args: "Fit curves with a shared radius" if args.get("shared_rg") else "Fit curve data",
    "analyze_tiff": lambda args: f"Analyze detector TIFFs: {short(args.get('operation'))}",
    "search_code_semantic": lambda args: describe(
        f"Search the code of {_repo(args)}", quote(args.get("query")), sep=": "
    ),
    "search_docs_local": lambda args: describe(
        f"Search the docs of {_repo(args)}", quote(args.get("query")), sep=": "
    ),
    "list_indexed_repositories": lambda args: "List the indexed repositories",
    "start_research": lambda args: describe(
        f"Start background research with the {_specialist(args)}",
        quote(args.get("objective")),
        sep=": ",
    ),
    "check_research": lambda args: "Check on background research",
    "list_research": lambda args: "List background research",
    "tavily_search": lambda args: describe("Search the web", quote(args.get("query")), sep=": "),
    "tavily_extract": lambda args: describe("Read a web page", quote(args.get("url")), sep=": "),
    "SpecialistReport": _report,
}
