"""Tool ownership for the neutron-research specialist."""

from __future__ import annotations

from typing import Any

from juena.tools.tavily import tavily_extract

FILESYSTEM_TOOL_DESCRIPTIONS = {
    "ls": (
        "List `/findings` to see what earlier specialists established, or `/inputs` "
        "for pasted material, or `/workspace` for shared user files (read-only)."
    ),
    "read_file": (
        "Read staged user inputs with line numbers. Use this for uploaded notes, "
        "tables, scripts, or experiment context supplied by the user."
    ),
    "grep": "Search staged user inputs for exact terms or values.",
    "glob": "Find staged files by a precise filename or extension pattern.",
    "write_file": (
        "Write to `/findings/<topic>.md` only when the objective asks you to record "
        "findings; otherwise the report is the result. `/inputs` is read-only and this "
        "release has no execution workspace."
    ),
    "edit_file": (
        "Edit disposable scratch notes, or extend an existing `/findings/<topic>.md` "
        "rather than starting a second file on the same topic. `/inputs` is read-only."
    ),
}

WRITE_NOTES_DESCRIPTION = (
    "Write `/findings/neutron-research.md`, your notes for the next question, in the same "
    "step as the report. This replaces the whole file, so give its complete new text. Create "
    "another `/findings/<topic>.md` only when the objective asks for one."
)


def build_tools(tavily_tool: Any | None) -> list[Any]:
    """Expose Tavily only when configured.

    Args:
        tavily_tool: The web search tool, or None.

    Returns:
        Web search and page reading when the tool is given, otherwise nothing.
    """

    return [tavily_tool, tavily_extract] if tavily_tool is not None else []
