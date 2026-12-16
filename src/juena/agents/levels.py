"""Thinking levels: how hard a specialist works on one delegation.

The user picks a level per message in the sidebar. Core enforces it (see
``juena_core.agents.thinking_level``); this module says what each level means.

A budget counts research tool calls per specialist delegation, including its
clarification resumes. ``ask_user`` and the report do not count. A supervisor
that delegates twice grants two budgets. The report is forced
``REPORT_RESERVE`` (10) calls before the budget, so:

- Balanced: report-only after 30 counted calls, hard ceiling 40.
- Deep: report-only after 140 counted calls, hard ceiling 150 (today's limit).

Interactive neutron research has separate web limits in neutron_research/web.py.
Background research has no levels and keeps its 400-call budget.
A turn sent without a level (an API caller) also works without levels.

The sidebar's labels and hints live in ``app/sidebar.py``, so the UI process
does not import the agent runtime this module needs.
"""

from __future__ import annotations

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import SystemMessage

from juena_core.agents.specialist_outcome import ReportWhenToolsRunOutMiddleware
from juena_core.agents.specialist_runtime import SPECIALIST_TOOL_CALL_LIMIT
from juena_core.agents.thinking_level import TURN_LEVEL_KEY, Level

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

PHYSICS_ONLY = "[physics]"
SINGLE_SOURCE = "[source]"

NEUTRON_LEVELS = {
    "balanced": Level(
        label="Balanced",
        tool_budget=BALANCED_TOOL_BUDGET,
        strategy=(
            "Keep the finding to a short paragraph. Give the mechanism and the decisive "
            "constraint or practical check. Omit optional examples and side calculations. "
            "One authoritative source can settle a lookup. Stop when you can support the answer."
        ),
    ),
    "deep": Level(
        label="Deep",
        tool_budget=DEEP_TOOL_BUDGET,
        strategy=(
            "Test the conclusion against a plausible counterexample. State the conditions "
            "under which it holds. For competing explanations, predict how one check would "
            "differ under each and what it cannot rule out. Keep the finding to the key "
            "mechanism and its limits. Check units and conventions. Leave out auxiliary "
            "equations and examples unless requested. For a lookup, verify the configuration "
            "and return just the requested facts with their source."
        ),
    ),
}


class NeutronAnswerMiddleware(AgentMiddleware):
    """Preserve the turn's scientific depth through delegation and final synthesis."""

    async def awrap_model_call(self, request, handler):
        level = request.state.get(TURN_LEVEL_KEY)
        if level not in NEUTRON_LEVELS:
            return await handler(request)
        guidance = (
            "Unless the user asks for detail, aim for 120 words. Give the direct result "
            "and its conditions. Preserve uncertainty even when brief. Include a practical "
            "check only if asked, and say what it would suggest without claiming proof. "
            "Omit optional examples and assumptions about the sample."
            if level == "balanced"
            else "For a lookup, give only the requested values, conditions and citation. "
            "Never infer how a configuration works from a different one. For a conceptual "
            "question, aim for 180 words unless more detail is requested. Explain the mechanism "
            "and the assumption that most affects the result. Use only the governing relation. "
            "For competing explanations give one discriminating check, what each outcome "
            "would suggest and what could still coexist. Stop there."
        )
        note = (
            f"For the neutron specialist in {NEUTRON_LEVELS[level].label} mode, start the task "
            f"description with {PHYSICS_ONLY} when established physics alone can answer the "
            "question, including conceptual explanations and qualitative diagnoses. "
            "This disables browsing. For a lookup from one specified page or table, use "
            f"{SINGLE_SOURCE} instead. Omit both prefixes for files, findings, general numeric "
            "lookups, instrument comparisons, literature, requested citations across sources "
            "or uncertain facts that need checking. "
            "For a standalone question the description is just the prefix if applicable and "
            "the verbatim question. Do not expand it into a list of subtasks. "
            "Do not restart a finished search. In your final neutron answer omit unrequested "
            "numerical examples, extra table columns and tangential advice. Keep only claims "
            "that follow under the stated conditions. Express non-unique diagnoses as hypotheses. "
            + guidance
        )
        blocks = [*request.system_message.content_blocks, {"type": "text", "text": note}]
        return await handler(request.override(system_message=SystemMessage(content_blocks=blocks)))
