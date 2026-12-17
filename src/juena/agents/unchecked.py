"""Mark answers that rest on the model's memory instead of a source.

Without a web source the neutron specialist can be confidently wrong. The server
decides this from the tools that ran, not from what the model says about itself:

1. ``NoSourceMiddleware`` adds a line to a specialist report that used no source.
2. ``UncheckedAnswerMiddleware`` finds that line, tells the supervisor to say so
   first, and marks the answer, so the page can show a note under it.
"""

from __future__ import annotations

import re

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

NO_SOURCE = (
    "No web page or user file was read for this report. Its facts come from the "
    "model's memory."
)
#: Set in the answer's ``response_metadata``, which reaches the page and is never
#: sent to a model.
UNCHECKED_KEY = "unchecked"

_SAY_SO = (
    "A specialist report of this turn used no source. Begin the answer with one short "
    "sentence that says it comes from memory and was not checked. Word its values and "
    "directions as a recollection, not as established or certain. If another report of "
    "this turn does name sources, say which part was not checked."
)
_WEB_TOOLS = {"tavily_search", "tavily_extract"}
_USER_FILES = ("/workspace/", "/inputs/")
_URL = re.compile(r"https?://[^\s<>()\[\]\"'`]+")


def _urls(message) -> set[str]:
    return {url.rstrip(".,;:") for url in _URL.findall(message.text)}


def _used_a_source(messages) -> bool:
    """Return whether a web result or a user's file was read.

    Args:
        messages: One specialist run.

    Returns:
        True when a web tool returned a page address or a user's file was opened.
        A failed search returns no address.
    """
    paths = {
        call["id"]: str(call["args"].get("file_path", ""))
        for message in messages if isinstance(message, AIMessage)
        for call in message.tool_calls
    }
    return any(
        (message.name in _WEB_TOOLS and bool(_urls(message)))
        or (message.name == "read_file" and paths.get(message.tool_call_id, "").startswith(_USER_FILES))
        for message in messages
        if isinstance(message, ToolMessage) and message.status != "error"
    )


def _is_unchecked(messages) -> bool:
    """Return whether this turn has a report without a source.

    A follow-up may take a value from the specialist's notes without a new search.
    Its report then names an address that an earlier, checked report of this chat
    already had, and counts as checked.

    Args:
        messages: The supervisor's chat history.

    Returns:
        True when the answer needs the note.
    """
    # Guidance sent while a response runs does not start a new turn.
    start = max((
        index for index, message in enumerate(messages)
        if isinstance(message, HumanMessage) and "steering" not in message.additional_kwargs
    ), default=0)
    checked = {
        url for message in messages[:start]
        if isinstance(message, ToolMessage) and NO_SOURCE not in message.text
        for url in _urls(message)
    }
    return any(
        NO_SOURCE in message.text and not checked & _urls(message)
        for message in messages[start:] if isinstance(message, ToolMessage)
    )


class NoSourceMiddleware(AgentMiddleware):
    """Say in the specialist's report when it used no source.

    Must come before ``SpecialistOutcomeMiddleware`` in the list. ``after_agent``
    runs from last to first, so the report is complete by then.
    """

    def after_agent(self, state, runtime):
        """Add the line to a report without a source.

        Args:
            state: The specialist's state, ending with the report.
            runtime: Unused.

        Returns:
            The extended report, or None when a source was used.
        """
        if _used_a_source(state["messages"]):
            return None
        report = state["messages"][-1]
        return {"messages": [report.model_copy(update={"content": f"{report.text}\n\n{NO_SOURCE}"})]}


class UncheckedAnswerMiddleware(AgentMiddleware):
    """Let the supervisor's answer say that it was not checked, and mark it."""

    async def awrap_model_call(self, request, handler):
        """Add the instruction, then mark the answer.

        The mark is set here and not after the run, because the page receives a
        finished message only once, right after the model call.

        Args:
            request: The model request.
            handler: Calls the model.

        Returns:
            The model's response.
        """
        if not _is_unchecked(request.state["messages"]):
            return await handler(request)
        blocks = [*request.system_message.content_blocks, {"type": "text", "text": _SAY_SO}]
        response = await handler(request.override(system_message=SystemMessage(content_blocks=blocks)))
        answer = response.result[-1]
        if isinstance(answer, AIMessage) and not answer.tool_calls:
            answer.response_metadata[UNCHECKED_KEY] = True
        return response
