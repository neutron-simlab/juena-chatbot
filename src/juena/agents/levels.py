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
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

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
#: Added by the server, not the model: see NeutronAnswerMiddleware.
FOLLOW_UP = "[follow-up]"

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


def _delegations(messages) -> list[dict]:
    """Return the supervisor's calls to specialists since the user's message, in order.

    Args:
        messages: The supervisor's chat history.

    Returns:
        The ``task`` calls.
    """
    calls = []
    for message in reversed(messages):
        # Guidance sent while a response runs does not start a new turn.
        if isinstance(message, HumanMessage) and "steering" not in message.additional_kwargs:
            break
        if isinstance(message, AIMessage):
            calls = [call for call in message.tool_calls if call["name"] == "task"] + calls
    return calls


class NeutronAnswerMiddleware(AgentMiddleware):
    """Tell the supervisor how to delegate a neutron question and how to answer it.

    The answer rules, including the length, are added only when the neutron
    specialist alone worked on the turn, so software answers keep their detail.

    Every delegation starts a new web allowance, so delegating again in the
    same turn would double it. Such a call is marked as a follow-up, which
    gets the smaller allowance.
    """

    def __init__(self, specialist_name: str) -> None:
        """Initialize the middleware.

        Args:
            specialist_name: The name the supervisor calls the neutron specialist by.
        """
        super().__init__()
        self.specialist_name = specialist_name

    async def awrap_model_call(self, request, handler):
        """Add the turn's neutron guidance to the supervisor's system prompt.

        Args:
            request: The model request.
            handler: Calls the model.

        Returns:
            The model's response.
        """
        level = request.state.get(TURN_LEVEL_KEY)
        if level not in NEUTRON_LEVELS:
            return await handler(request)
        note = (
            f"For the neutron specialist in {NEUTRON_LEVELS[level].label} mode, start the task "
            f"description with {PHYSICS_ONLY} when the question asks how or why and established "
            "physics alone can answer it, including conceptual explanations, derivations and "
            "qualitative diagnoses. This leaves one search and one page read. Being sure of "
            "an answer is not a reason to use it. For a lookup from one specified page or table, "
            f"use {SINGLE_SOURCE} instead. Omit both prefixes for files, findings, measured or "
            "tabulated values, the size or direction of a measured effect, instrument facts and "
            "comparisons, literature, requested citations across sources, disputed claims "
            "or uncertain facts that need checking. "
            "For a standalone question the description is just the prefix if applicable and "
            "the verbatim question. Do not expand it into a list of subtasks. For a follow-up "
            "question add one sentence that says what it refers to. The specialist has its own "
            "notes from this chat, so do not retype earlier results. "
            "Do not restart a finished search."
        )
        calls = _delegations(request.state["messages"])
        if calls and all(call["args"].get("subagent_type") == self.specialist_name for call in calls):
            note += (
                " In your final neutron answer omit unrequested "
                "numerical examples, percentages, extra table columns and tangential advice. Keep "
                "only claims that follow under the stated conditions. Express non-unique diagnoses "
                "as hypotheses. If the report lists a fact you use as not checked, say so. "
                "After each looked-up fact put a Markdown link to its page, with the full URL "
                "from the report. Never make up a URL. "
            ) + (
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
        blocks = [*request.system_message.content_blocks, {"type": "text", "text": note}]
        return await handler(request.override(system_message=SystemMessage(content_blocks=blocks)))

    async def awrap_tool_call(self, request, handler):
        """Mark a neutron delegation that follows another one in the same turn.

        Args:
            request: The tool call request.
            handler: Runs the tool.

        Returns:
            The tool's result.
        """
        call = request.tool_call
        neutron = [
            c["id"] for c in _delegations(request.state["messages"])
            if c["args"].get("subagent_type") == self.specialist_name
        ]
        if request.state.get(TURN_LEVEL_KEY) in NEUTRON_LEVELS and call["id"] in neutron[1:]:
            objective = call["args"].get("description")
            if isinstance(objective, str) and not objective.lstrip().startswith((PHYSICS_ONLY, SINGLE_SOURCE)):
                args = {**call["args"], "description": f"{FOLLOW_UP} {objective}"}
                request = request.override(tool_call={**call, "args": args})
        return await handler(request)
