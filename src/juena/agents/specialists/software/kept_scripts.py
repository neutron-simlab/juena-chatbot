"""Keep the scripts a successful command ran, so the scientist can run them again.

Each answer gets its own sandbox, which is deleted afterwards; only files under
`/workspace/outputs` are saved in the chat. A script the specialist wrote to
`/workspace/.scratch` would be lost with the sandbox. After every successful
command, the scripts it named are therefore copied to `/workspace/outputs/scripts`,
where the sandbox's usual collection saves them and attaches them to the answer.
"""

from __future__ import annotations

import posixpath
import shlex
from pathlib import PurePosixPath

from deepagents.backends.protocol import SandboxBackendProtocol
from juena_core.schema.interrupts import ExecutionEvidence
from langchain.agents.middleware import AgentMiddleware, wrap_tool_call
from langchain_core.messages import ToolMessage
from langgraph.types import Command

WORKSPACE = PurePosixPath("/workspace")
SCRATCH = WORKSPACE / ".scratch"
KEPT = WORKSPACE / "outputs" / "scripts"
#: The chat saves these folders already: results, and the scientist's own uploads.
SAVED = (WORKSPACE / "outputs", WORKSPACE / "uploads")
#: Script types the chat can offer for download.
SCRIPT_TYPES = (".py", ".sh")


def scripts_in(command: str) -> list[PurePosixPath]:
    """The scripts under `/workspace` that a shell command names, each once.

    Commands start in `/workspace`, so `.scratch/fit.py` means `/workspace/.scratch/fit.py`.

    Args:
        command: The shell command, as the specialist wrote it.

    Returns:
        Absolute paths in the order the command names them; empty when the
        command cannot be split into words, e.g. for an unclosed quote.
    """
    words = shlex.shlex(command, posix=True, punctuation_chars=True)
    words.whitespace_split = True
    try:
        names = list(words)
    except ValueError:
        return []
    found = []
    for name in names:
        path = PurePosixPath(posixpath.normpath(posixpath.join(str(WORKSPACE), name)))
        if (
            path.suffix in SCRIPT_TYPES
            and path.is_relative_to(WORKSPACE)
            and not any(path.is_relative_to(folder) for folder in SAVED)
        ):
            found.append(path)
    return list(dict.fromkeys(found))


def kept_path(script: PurePosixPath) -> PurePosixPath:
    """Where a script is kept: `.scratch/fit.py` as `scripts/fit.py`, `tools/fit.py` as `scripts/tools/fit.py`.

    Args:
        script: An absolute path under `/workspace`.

    Returns:
        The path under `/workspace/outputs/scripts`.
    """
    if script.is_relative_to(SCRATCH):
        return KEPT / script.relative_to(SCRATCH)
    return KEPT / script.relative_to(WORKSPACE)


def copy_command(scripts: list[PurePosixPath]) -> str:
    """One shell command that copies each script that exists, and prints what it copied.

    A word in a command can look like a script without being one (`echo fit.py`).
    Such a name is skipped here, because asking the sandbox to read a missing file
    would end the analysis. Symbolic links are skipped too: they can point anywhere.

    Args:
        scripts: Absolute paths under `/workspace`.

    Returns:
        The command; it fails only if a copy that was started failed.
    """
    steps = []
    for script in scripts:
        source, target = shlex.quote(str(script)), shlex.quote(str(kept_path(script)))
        folder = shlex.quote(str(kept_path(script).parent))
        steps.append(
            f"if [ -f {source} ] && [ ! -L {source} ]; then "
            f"mkdir -p {folder} && cp -- {source} {target} && printf '%s\\n' {source}; fi"
        )
    return " && ".join(steps)


def _tool_message(result: ToolMessage | Command) -> ToolMessage | None:
    if isinstance(result, ToolMessage):
        return result
    update = result.update if isinstance(result.update, dict) else {}
    return next((m for m in reversed(update.get("messages", [])) if isinstance(m, ToolMessage)), None)


def _succeeded(result: ToolMessage | Command) -> bool:
    update = result.update if isinstance(result, Command) and isinstance(result.update, dict) else {}
    events = update.get("execution_events") or []
    return bool(events) and ExecutionEvidence.model_validate(events[-1]).succeeded


def keep_scripts(backend: SandboxBackendProtocol) -> AgentMiddleware:
    """Middleware that keeps the scripts of every successful `execute` call.

    It must come before `SandboxExecutionMiddleware` in the specialist's list, so it
    sees that middleware's record of whether the command succeeded. The copy runs
    after that record is closed, so it is not counted as a second execution.

    Args:
        backend: The specialist's sandbox backend.

    Returns:
        The middleware.
    """

    @wrap_tool_call(name="KeepScripts")
    async def keep(request, handler):
        result = await handler(request)
        if request.tool_call["name"] != "execute" or not _succeeded(result):
            return result
        message = _tool_message(result)
        scripts = scripts_in(str(request.tool_call["args"].get("command", "")))
        if message is None or not scripts:
            return result
        copied = await backend.aexecute(copy_command(scripts), timeout=60)
        named = {str(script) for script in scripts}
        kept = [line for line in copied.output.splitlines() if line in named]
        if copied.exit_code == 0 and kept:
            message.content = (
                f"{message.text}\n\nThe application kept the scripts this command ran and attached them "
                f"to the answer, so the scientist can run them again: {', '.join(kept)}. "
                f"Do not copy them yourself."
            )
        return result

    return keep
