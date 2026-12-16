"""Thinking levels: how hard a specialist works on one delegation.

The user picks a level per message in the sidebar. Core enforces it (see
``juena_core.agents.thinking_level``); this module says what each level means.

A budget counts research tool calls per specialist delegation, including its
clarification resumes. ``ask_user`` and the report do not count. A supervisor
that delegates twice grants two budgets. The report is forced
``REPORT_RESERVE`` (10) calls before the budget, so:

- Balanced: report-only after 30 counted calls, hard ceiling 40.
- Deep: report-only after 140 counted calls, hard ceiling 150 (today's limit).

The neutron specialist's limits of 20 Tavily searches and 6 extracts apply at
both levels. Background research has no levels and keeps its 400-call budget.
A turn sent without a level (an API caller) also works without levels.

The sidebar's labels and hints live in ``app/sidebar.py``, so the UI process
does not import the agent runtime this module needs.
"""

from __future__ import annotations

from juena_core.agents.specialist_outcome import ReportWhenToolsRunOutMiddleware
from juena_core.agents.specialist_runtime import SPECIALIST_TOOL_CALL_LIMIT
from juena_core.agents.thinking_level import Level

BALANCED_TOOL_BUDGET = 40
DEEP_TOOL_BUDGET = SPECIALIST_TOOL_CALL_LIMIT

#: The level a new message starts with.
DEFAULT_LEVEL = "balanced"

_RESERVE = ReportWhenToolsRunOutMiddleware.REPORT_RESERVE


def _calls_before_report(budget: int) -> str:
    return f"You have about {budget - _RESERVE} research tool calls before you must submit the report."


SPECIALIST_LEVELS: dict[str, Level] = {
    "balanced": Level(
        label="Balanced",
        tool_budget=BALANCED_TOOL_BUDGET,
        strategy=(
            "Research what the objective asks, and read further only where the answer "
            "depends on it. Stop as soon as the requested facts are supported. "
            + _calls_before_report(BALANCED_TOOL_BUDGET)
        ),
    ),
    "deep": Level(
        label="Deep",
        tool_budget=DEEP_TOOL_BUDGET,
        strategy=(
            "Cross-check material claims where uncertainty matters, such as source tables, "
            "units and conflicting values, and stop when the requested evidence is "
            "sufficient. A lookup the catalogue answers is still finished from the "
            "catalogue. Put the questions you could not settle in the report's limitations. "
            + _calls_before_report(DEEP_TOOL_BUDGET)
        ),
    ),
}
