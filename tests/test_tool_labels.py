"""How JüNA's own tools read in the activity log."""

from juena_core.schema.agents import SpecialistReport
from juena_core.server.streaming.tool_labels import DEFAULT_TOOL_LABELS, describe_tool_call
from langchain.agents.structured_output import ToolStrategy

from juena.server.tool_labels import JUENA_TOOL_LABELS
from juena.tools.repo_search import build_code_chat_tools
from juena.tools.research import build_research_tools
from juena.tools.detector import analyze_tiff
from juena.tools.sans import fit_data, inspect_data, plot_data
from juena.tools.source_research import build_source_tools


def test_every_label_names_a_tool_juena_builds() -> None:
    """A misspelt name would silently fall back to the generic line."""
    built = {tool.name for tool in build_code_chat_tools(None, None)}
    built |= {tool.name for tool in build_research_tools(["software-specialist"])}
    built.update(("tavily_search", "tavily_extract"))
    built.add(analyze_tiff.name)
    built.update(tool.name for tool in build_source_tools(None, None, None))
    built.update(tool.name for tool in (inspect_data, plot_data, fit_data))
    built.update(spec.name for spec in ToolStrategy(SpecialistReport).schema_specs)
    built.update(DEFAULT_TOOL_LABELS)  # core's own tools, which a label here may reword

    assert set(JUENA_TOOL_LABELS) <= built


def test_juena_tools_read_as_actions() -> None:
    def line(name: str, **args) -> str:
        return describe_tool_call(name, args, JUENA_TOOL_LABELS)

    assert line("research_repository", repo="sasmodels") == "Locate a definition in `sasmodels`"
    assert line("verify_call", repo="mdanse") == "Trace a Python call in `mdanse`"
    assert line("fit_data", shared_rg=True) == "Fit curves with a shared radius"
    assert line("search_code_semantic", repo_id="jscatter", query="sphere form factor") == (
        "Search the code of `jscatter`: “sphere form factor”"
    )
    assert line("search_docs_local", repo_id="all", query="install") == (
        "Search the docs of all repositories: “install”"
    )
    assert line(
        "start_research", specialist="neutron-research-specialist", objective="Find the flux"
    ) == "Start background research with the neutron research specialist: “Find the flux”"
    assert line("tavily_search", query="FRM II") == "Search the web: “FRM II”"
    assert line("tavily_extract", url="https://example.org") == "Read a web page: “https://example.org”"
    asked = "Ask the neutron research specialist: “Why is it broad?”"
    for tag in ("", "[physics] ", "[source] "):
        assert line(
            "task", subagent_type="neutron-research-specialist", description=f"{tag}Why is it broad?"
        ) == asked
    assert line("SpecialistReport", status="completed", finding="…") == "Report the findings"
    assert line("SpecialistReport", status="blocked", finding="…") == "Report that the work is blocked"
