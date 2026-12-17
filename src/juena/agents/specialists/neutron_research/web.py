"""Per-delegation limits on interactive neutron web research."""

from __future__ import annotations

from typing import Annotated

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from typing_extensions import NotRequired

from juena.agents.levels import FOLLOW_UP, PHYSICS_ONLY, SINGLE_SOURCE

_LIMITS = {
    "balanced": {"tavily_search": 3, "tavily_extract": 2},
    "deep": {"tavily_search": 10, "tavily_extract": 5},
}
# The supervisor can mistake "I know this" for "this needs no source", so a
# physics question keeps enough web access to check its decisive fact.
_PHYSICS_LIMITS = {"tavily_search": 1, "tavily_extract": 1}
_PHYSICS_TOOLS = {"ask_user", "read_file", "write_file", *_PHYSICS_LIMITS}
# What is left to do once the web is spent: search and read a saved page, and
# write the notes. With every tool still open, the model sometimes kept
# calling ls and grep without a purpose, because it must always call a tool.
_LOCAL_TOOLS = {"grep", "read_file", "write_file", "edit_file"}
_LOCAL_ROUNDS = 3
# How to work on each kind of question, added to the system prompt.
_NOTES = {
    PHYSICS_ONLY: (
        "Answer this physics question from established principles. Do not browse to "
        "confirm a textbook mechanism. A requested measured value, the size or "
        "direction of a measured effect, an instrument fact or a disputed claim needs "
        "a source even if you are sure of it. Check the decisive one with the one "
        "search and one page read you have. In limitations, list every such fact you "
        "state from memory as not checked. For a qualitative question use relative "
        "magnitudes only and omit example numbers. State what is held "
        "fixed. Check whether each trend can reverse if an assumption changes. "
        "Discuss only the leading alternatives. Observations may support several "
        "causes at once. Do not assign a unique cause to a non-unique signature. If you "
        "suggest a check, name the quantity to compare, with anything the check itself "
        "changes divided out, such as concentration, thickness or counting time."
    ),
    SINGLE_SOURCE: (
        "Use the specified source only. If given a URL, extract it directly. For a "
        "table read the full page without a query and check the header. Search only "
        "to locate the source or a mirror. Report just the requested facts and link. Add "
        "nothing about the subject that the source does not say, not even as background."
    ),
    FOLLOW_UP: (
        "An earlier run already worked on this question. Build on what the objective "
        "says it established, search only for what is still missing, then report."
    ),
}
# Sent as the last message. In the system prompt the model overlooked these,
# still wanted one more search, and filled the report with a placeholder.
_WEB_NAMES = {"tavily_search": "web searches", "tavily_extract": "page reads"}
_ONE_SPENT = (
    "Web allowance left for this task: {left}. Use it only to close a gap that "
    "matters for the answer. Otherwise write your notes and the SpecialistReport now."
)
_WEB_SPENT = (
    "Your web searches and page reads for this task are used up, and no tool can search "
    "again. Do not plan another search. Write your notes and the SpecialistReport now, in one "
    "step, from the evidence above. Put the actual result in `finding`, the sources in "
    "`evidence` and every open gap in `limitations`. Use a local tool first only to read a "
    "page that was saved to a file."
)
# Keep the existing ceiling for API clients that send no thinking level.
_UNLEVELLED = {"tavily_search": 20, "tavily_extract": 6}


class WebState(AgentState):
    """What one delegation may still do on the web."""

    web_scope: NotRequired[Annotated[str, PrivateStateAttr]]
    web_remaining: NotRequired[Annotated[dict[str, int], PrivateStateAttr]]
    local_rounds: NotRequired[Annotated[int, PrivateStateAttr]]


def _remaining(state) -> dict[str, int]:
    """Return the web calls left.

    A delegation that paused for the user before these limits existed has none
    recorded, because a resume does not run ``before_agent`` again.

    Args:
        state: The specialist's state.

    Returns:
        The calls left for each web tool.
    """
    return state.get("web_remaining", _UNLEVELLED)


class NeutronWebMiddleware(AgentMiddleware):
    """Count web calls, including parallel ones, before they run and refuse the rest."""

    state_schema = WebState

    def before_agent(self, state, runtime):
        """Set the delegation's allowance from its level and the objective's prefix.

        Args:
            state: The specialist's state, ending with the objective.
            runtime: The LangGraph runtime, whose context names the level.

        Returns:
            The state update.
        """
        context = runtime.context
        level = context.get("level") if isinstance(context, dict) else getattr(context, "level", None)
        objective = state["messages"][-1].text.lstrip()
        scope = next((tag for tag in (PHYSICS_ONLY, SINGLE_SOURCE, FOLLOW_UP) if objective.startswith(tag)), "")
        limits = _LIMITS.get(level, _UNLEVELLED)
        if scope == PHYSICS_ONLY:
            limits = _PHYSICS_LIMITS
        elif scope:
            limits = _LIMITS["balanced"]
        return {"web_scope": scope, "web_remaining": limits.copy(), "local_rounds": 0}

    async def awrap_model_call(self, request, handler):
        """Offer only the tools still allowed and tell the model what that means.

        Args:
            request: The model request.
            handler: Calls the model.

        Returns:
            The model's response.
        """
        remaining = _remaining(request.state)
        scope = request.state.get("web_scope", "")
        tools = [t for t in request.tools if remaining.get(t.name, 1) > 0]
        if scope == PHYSICS_ONLY:
            tools = [t for t in tools if t.name in _PHYSICS_TOOLS]
        messages = request.messages
        if not any(remaining.values()):
            rounds_left = _LOCAL_ROUNDS - request.state.get("local_rounds", 0)
            allowed = _LOCAL_TOOLS if rounds_left > 0 else {"write_file"}
            tools = [t for t in tools if t.name in allowed]
            messages = [*messages, HumanMessage(content=_WEB_SPENT)]
        elif not all(remaining.values()):
            left = " and ".join(f"{count} {_WEB_NAMES[name]}" for name, count in remaining.items())
            messages = [*messages, HumanMessage(content=_ONE_SPENT.format(left=left))]
        system = request.system_message
        if scope:
            system = SystemMessage(content_blocks=[*system.content_blocks, {"type": "text", "text": _NOTES[scope]}])
        return await handler(request.override(tools=tools, messages=messages, system_message=system))

    def after_model(self, state, runtime):
        """Spend the allowance on the model's web calls in order and refuse the rest.

        Args:
            state: The specialist's state, holding the model's latest message.
            runtime: Unused.

        Returns:
            The new allowance and the refusals, or None when nothing changed.
        """
        # Registered last, so this runs before the shared budget counts the batch.
        # A structured report can already have a ToolMessage after the batch.
        message = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
        if message is None:
            return None
        before = _remaining(state)
        remaining = before.copy()
        refused = []
        for call in message.tool_calls:
            name = call["name"]
            if name not in remaining:
                continue
            if remaining[name] > 0:
                remaining[name] -= 1
            else:
                refused.append(ToolMessage(
                    name=name, tool_call_id=call["id"], status="error",
                    content=f"Web limit reached for {name}. Finish from available evidence and state any gaps.",
                ))
        update = {}
        if remaining != before:
            update["web_remaining"] = remaining
        elif not any(remaining.values()):
            update["local_rounds"] = state.get("local_rounds", 0) + 1
        if refused:
            update["messages"] = refused
        return update or None
