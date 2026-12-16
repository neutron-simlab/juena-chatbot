"""Per-delegation limits on interactive neutron web research."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from typing_extensions import NotRequired

from juena.agents.levels import PHYSICS_ONLY, SINGLE_SOURCE

_LIMITS = {
    "balanced": {"tavily_search": 3, "tavily_extract": 2},
    "deep": {"tavily_search": 10, "tavily_extract": 5},
}
# Keep the existing ceiling for API clients that send no thinking level.
_UNLEVELLED = {"tavily_search": 20, "tavily_extract": 6}


class WebState(AgentState):
    web_scope: NotRequired[Annotated[str, PrivateStateAttr]]
    wrap_up: NotRequired[Annotated[bool, PrivateStateAttr]]
    web_remaining: NotRequired[Annotated[dict[str, int], PrivateStateAttr]]
    web_seen: NotRequired[Annotated[list[str], PrivateStateAttr]]
    web_stalled: NotRequired[Annotated[int, PrivateStateAttr]]


def _evidence(message: ToolMessage) -> list[str]:
    """Ignore search wording, ranking, scores and response times."""
    if message.status == "error":
        return []
    if message.name == "tavily_extract":
        return [message.text] if message.text.startswith("Source: ") else []
    try:
        search = json.loads(message.text)
    except ValueError:
        return []
    if not isinstance(search, dict):
        return []
    return [
        f"{hit.get('url')} {hit['content']}"
        for hit in search.get("results") or [] if isinstance(hit, dict) and hit.get("content")
    ]


class NeutronWebMiddleware(AgentMiddleware):
    """Count parallel calls before dispatch. One completed batch is one progress check."""

    state_schema = WebState

    def before_agent(self, state, runtime):
        context = runtime.context
        level = context.get("level") if isinstance(context, dict) else getattr(context, "level", None)
        objective = state["messages"][-1].text.lstrip()
        scope = next((tag for tag in (PHYSICS_ONLY, SINGLE_SOURCE) if objective.startswith(tag)), "")
        limits = _LIMITS.get(level, _UNLEVELLED)
        if scope == PHYSICS_ONLY:
            limits = dict.fromkeys(limits, 0)
        elif scope == SINGLE_SOURCE:
            limits = _LIMITS["balanced"]
        return {
            "web_scope": scope, "web_remaining": limits.copy(),
            "web_seen": [], "web_stalled": 0, "wrap_up": False,
        }

    def before_model(self, state, runtime):
        seen = set(state["web_seen"])
        batch = set()
        web = False
        for message in reversed(state["messages"]):
            if isinstance(message, AIMessage):
                break
            if isinstance(message, ToolMessage) and message.name in _UNLEVELLED:
                web = True
                for text in _evidence(message):
                    batch.add(hashlib.sha256(" ".join(text.split()).encode()).hexdigest())
        if not web:
            return None
        stalled = 0 if batch - seen else state["web_stalled"] + 1
        update = {"web_seen": sorted(seen | batch), "web_stalled": stalled}
        if stalled >= 2:
            update["web_remaining"] = dict.fromkeys(state["web_remaining"], 0)
        return update

    async def awrap_model_call(self, request, handler):
        remaining = request.state["web_remaining"]
        tools = [t for t in request.tools if remaining.get(t.name, 1) > 0]
        if request.state["web_scope"] == PHYSICS_ONLY:
            tools = [t for t in tools if t.name == "ask_user"]
            note = (
                "This is a self-contained physics question. Submit the report from established "
                "principles. For a qualitative question use relative magnitudes only. Omit "
                "tabulated values, example numbers and digressions. State what is held "
                "fixed. Check whether each trend can reverse if an assumption changes. "
                "Discuss only the leading alternatives. Observations may support several "
                "causes at once. Do not assign a unique cause to a non-unique signature."
            )
        elif not any(remaining.values()):
            # Allow one final local batch for an offloaded table or required findings.
            if request.state["wrap_up"]:
                tools = []
            note = (
                "Web research is finished. Complete any required local reads or findings "
                "and submit the report now. State gaps in limitations."
            )
        elif request.state["web_scope"] == SINGLE_SOURCE:
            note = (
                "Use the specified source only. If given a URL, extract it directly. For a "
                "table read the full page without a query and check the header. Search only "
                "to locate the source or a mirror. Report just the requested facts and link."
            )
        elif len(tools) == len(request.tools):
            return await handler(request)
        else:
            note = (
                "A web tool has reached its limit. Use only the available tools for "
                "essential verification, then report."
            )
        blocks = [*request.system_message.content_blocks, {"type": "text", "text": note}]
        return await handler(request.override(tools=tools, system_message=SystemMessage(content_blocks=blocks)))

    def after_model(self, state, runtime):
        # Registered last, so this runs before the shared budget counts the batch.
        # A structured report can already have a ToolMessage after the batch.
        message = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
        if message is None:
            return None
        remaining = state["web_remaining"].copy()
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
        if remaining != state["web_remaining"]:
            update["web_remaining"] = remaining
        elif not any(remaining.values()):
            update["wrap_up"] = True
        if refused:
            update["messages"] = refused
        return update or None
