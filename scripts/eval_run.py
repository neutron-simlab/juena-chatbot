"""Run JüNA on an evaluation dataset as a Langfuse experiment: `juena eval-run`.

Development only. It signs in through `/auth/dev-login` (AUTH_DEV_BYPASS) and
sends each question, in a new chat, through the running API exactly as the UI
would, so the run uses the real supervisor, specialists, tools and index.

Per question, Langfuse then holds an experiment trace with the answer and the
tool calls JüNA made, in the same session as JüNA's own full trace, plus three
scores computed here. An LLM judge and team labels are added in Langfuse
(deploy/LANGFUSE.md, "Evaluation").

The questions are public and written against the commit each repository was
indexed at. The run refuses to start when the index holds another commit, so
every run of a dataset measures the same code base.

Usage: python scripts/eval_run.py [--check] [--limit N] [--run-name NAME] [DATASET]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = REPO_ROOT / "eval/software-repos.jsonl"
PROMPTS = {
    "supervisor_prompt": REPO_ROOT / "src/juena/agents/SUPERVISOR.md",
    "software_prompt": REPO_ROOT / "src/juena/agents/specialists/software/AGENT.md",
}
FIELDS = ("id", "repo", "revision", "question", "expected_file", "expected_symbol")
EVIDENCE_CHARS = 4000
EVIDENCE_WAIT_SECONDS = 120
# A repository path with at least one directory, optionally behind JüNA's
# `/repos/<id>/` mount, and not part of a URL.
CITED_PATH = re.compile(r"(?<![\w/:.-])(?:/repos/(?P<repo>[\w.-]+)/)?(?P<path>(?:[\w.-]+/)+[\w.-]+\.\w+)")


@dataclass(frozen=True)
class Case:
    """One question with the file and symbol that answer it."""

    id: str
    repo: str
    revision: str
    question: str
    expected_file: str
    expected_symbol: str


def load_cases(path: Path) -> list[Case]:
    """Read a dataset file: one JSON object per line with exactly `FIELDS`.

    Raises:
        ValueError: A line lacks a field, has an extra one, or repeats an id.
    """

    cases = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if set(row) != set(FIELDS) or not all(isinstance(row[f], str) and row[f] for f in FIELDS):
            raise ValueError(f"{path.name}:{number}: needs exactly the fields {', '.join(FIELDS)}")
        cases.append(Case(**row))
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path.name}: duplicate ids")
    return cases


def _git(clone: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(clone), *args], capture_output=True, text=True, check=False)


def check_cases(cases: list[Case], indexed: dict[str, str], clone: Callable[[str], Path]) -> list[str]:
    """Return why cases cannot be run against this index, if they cannot.

    Args:
        cases: The dataset.
        indexed: The commit the index holds, by repository.
        clone: The local clone of a repository.
    """

    problems = []
    for case in cases:
        held = indexed.get(case.repo)
        if held != case.revision:
            problems.append(f"{case.id}: written against {case.repo}@{case.revision[:12]}, "
                            f"the index holds {held[:12] if held else 'nothing'}")
            continue
        shown = _git(clone(case.repo), "show", f"{case.revision}:{case.expected_file}")
        if shown.returncode != 0:
            problems.append(f"{case.id}: {case.expected_file} does not exist at {case.revision[:12]}")
        elif not re.search(rf"\b{re.escape(case.expected_symbol)}\b", shown.stdout):
            problems.append(f"{case.id}: {case.expected_symbol} is not in {case.expected_file}")
    return problems


def cited_paths(answer: str, repo: str) -> list[tuple[str, str]]:
    """Return the (repository, path) pairs an answer cites, in order, once each."""

    return list(dict.fromkeys((match["repo"] or repo, match["path"]) for match in CITED_PATH.finditer(answer)))


def _cites(answer: str, repo: str, path: str) -> bool:
    return any(found == repo and (cited == path or path.endswith(f"/{cited}"))
               for found, cited in cited_paths(answer, repo))


def expected_file_cited(*, output: dict, expected_output: dict, metadata: dict, **_: Any) -> Any:
    """1 when the answer names the expected file, else 0."""

    from langfuse import Evaluation

    return Evaluation(name="expected_file_cited",
                      value=float(_cites(output["answer"], metadata["repo"], expected_output["file"])))


def expected_file_consulted(*, output: dict, expected_output: dict, **_: Any) -> Any:
    """1 when a tool call or result in JüNA's trace mentions the expected file.

    Separates a retrieval failure (0) from an answer that ignored good
    evidence (1 here, 0 for `expected_file_cited`). No score without a trace.
    """

    from langfuse import Evaluation

    if not output["juena_traces"]:
        return []
    seen = any(expected_output["file"] in step["input"] + step["output"] for step in output["evidence"])
    return Evaluation(name="expected_file_consulted", value=float(seen))


def make_files_exist(clone: Callable[[str], Path]) -> Callable[..., Any]:
    """Build the evaluator that checks each cited file exists at the indexed commit.

    A cited path counts when a file at the commit ends with it, so a path given
    relative to a subdirectory is not mistaken for an invented one.
    """

    @cache
    def tree(repo: str, revision: str) -> tuple[str, ...]:
        return tuple(_git(clone(repo), "ls-tree", "-r", "--name-only", revision).stdout.splitlines())

    def cited_files_exist(*, output: dict, metadata: dict, **_: Any) -> Any:
        from langfuse import Evaluation

        cited = cited_paths(output["answer"], metadata["repo"])
        if not cited:
            return []
        missing = [f"{repo}:{path}" for repo, path in cited
                   if not any(name == path or name.endswith(f"/{path}")
                              for name in tree(repo, metadata["revision"] if repo == metadata["repo"] else "HEAD"))]
        return Evaluation(name="cited_files_exist", value=1 - len(missing) / len(cited),
                          comment=f"missing: {', '.join(missing)}" if missing else None)

    return cited_files_exist


def _clip(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    try:  # A tool result arrives as a serialized message; keep its content.
        parsed = json.loads(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("content"), str):
            text = parsed["content"]
    except ValueError:
        pass
    return text if len(text) <= EVIDENCE_CHARS else text[:EVIDENCE_CHARS] + " […]"


def session_observations(api: httpx.Client, session: str) -> list[dict]:
    """Return every observation Langfuse holds for a session."""

    rows: list[dict] = []
    params: dict[str, Any] = {"sessionId": session, "fields": "core,basic,io,model", "limit": 1000}
    while True:
        response = api.get("/v2/observations", params=params)
        response.raise_for_status()
        body = response.json()
        rows += body["data"]
        if not (cursor := body.get("meta", {}).get("cursor")):
            return rows
        params["cursor"] = cursor


def juena_evidence(rows: list[dict], exclude_trace: str | None) -> dict[str, Any]:
    """Pick JüNA's traces, tool calls and models from a session's observations."""

    rows = [row for row in rows if row["traceId"] != exclude_trace]
    tools = sorted((row for row in rows if row["type"] == "TOOL"), key=lambda row: row["startTime"])
    return {
        "juena_traces": sorted({row["traceId"] for row in rows}),
        "evidence": [{"tool": row["name"], "input": _clip(row.get("input") or ""),
                      "output": _clip(row.get("output") or "")} for row in tools],
        "models": sorted({row["model"] for row in rows if row["type"] == "GENERATION" and row.get("model")}),
    }


def wait_for_evidence(api: httpx.Client, session: str, exclude_trace: str | None) -> dict[str, Any]:
    """Wait until JüNA's trace has arrived and stopped growing, then read it."""

    deadline = time.monotonic() + EVIDENCE_WAIT_SECONDS
    previous = -1
    while True:
        rows = [row for row in session_observations(api, session) if row["traceId"] != exclude_trace]
        if (rows and len(rows) == previous) or time.monotonic() > deadline:
            return juena_evidence(rows, exclude_trace)
        previous = len(rows)
        time.sleep(5)


def run_metadata(cases: list[Case], indexed: dict[str, str]) -> dict[str, str]:
    """What a run measured: the code, the prompts and the index."""

    commit = _git(REPO_ROOT, "rev-parse", "HEAD").stdout.strip()
    changed = _git(REPO_ROOT, "status", "--porcelain", "--", "src").stdout.strip()
    return {
        "commit": commit + ("+uncommitted" if changed else ""),
        **{name: hashlib.sha256(path.read_bytes()).hexdigest()[:12] for name, path in PROMPTS.items()},
        # One key per repository: Langfuse drops trace metadata values over 200 characters.
        **{f"index_{repo}": indexed[repo] for repo in sorted({case.repo for case in cases})},
    }


def sign_in(api_url: str) -> str:
    """Return a session token for the development user."""

    from juena_core.server.identity import SESSION_COOKIE_NAME

    response = httpx.get(f"{api_url}/auth/dev-login", follow_redirects=False, timeout=30)
    token = response.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        raise SystemExit(f"{api_url}/auth/dev-login gave no session (HTTP {response.status_code}): "
                         "the evaluation needs a development API with AUTH_DEV_BYPASS=true.")
    return token


def main() -> int:
    """Check the dataset against the index, upload it and run the experiment."""

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", nargs="?", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--check", action="store_true", help="only check the dataset against the index")
    parser.add_argument("--limit", type=int, help="run only the first N questions")
    parser.add_argument("--run-name", help="name of this run in Langfuse (default: timestamped)")
    parser.add_argument("--api", default="http://127.0.0.1:8080", help="the development API")
    parser.add_argument("--langfuse", default="http://localhost:3000", help="the development Langfuse")
    args = parser.parse_args()

    from juena.indexing.rag_index import build_search_index
    from juena.indexing.repo_manager import RepoManager

    cases = load_cases(args.dataset)
    indexed = build_search_index().indexed_revisions()
    clone = RepoManager().local_root
    if problems := check_cases(cases, indexed, clone):
        print("The dataset does not match this index:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    print(f"{len(cases)} questions match the index.")
    if args.check:
        return 0

    from langfuse import Langfuse, propagate_attributes

    from juena.clients.client import AgentClient

    load_dotenv(os.getenv("JUENA_ENV_PATH") or REPO_ROOT / ".env", override=False)
    keys = (os.getenv("LANGFUSE_PUBLIC_KEY") or "", os.getenv("LANGFUSE_SECRET_KEY") or "")
    langfuse = Langfuse(public_key=keys[0], secret_key=keys[1], base_url=args.langfuse, tracing_enabled=True)
    api = httpx.Client(base_url=f"{args.langfuse}/api/public", auth=keys, timeout=30)
    agent = AgentClient(base_url=args.api, agent="juena", timeout=600, session_token=sign_in(args.api))

    name = args.dataset.stem
    langfuse.create_dataset(name=name, description=f"Public evaluation questions from eval/{args.dataset.name}")
    for case in cases:
        langfuse.create_dataset_item(
            dataset_name=name, id=f"{name}/{case.id}", input={"question": case.question},
            expected_output={"file": case.expected_file, "symbol": case.expected_symbol},
            metadata={"repo": case.repo, "revision": case.revision})
    wanted = [f"{name}/{case.id}" for case in cases][: args.limit]
    items = sorted((item for item in langfuse.get_dataset(name).items if item.id in wanted),
                   key=lambda item: wanted.index(item.id))

    def task(*, item: Any, **_: Any) -> dict[str, Any]:
        thread = str(uuid.uuid4())
        # The experiment trace joins JüNA's session, so one click shows both.
        with propagate_attributes(session_id=thread):
            agent.create_chat(thread, agent_id="juena", title=f"eval {item.id}")
            answer = ""
            for frame in agent.stream(item.input["question"], thread_id=thread):
                if getattr(frame, "type", None) == "ai" and frame.content:
                    answer = frame.content
            return {"answer": answer, "chat": thread,
                    **wait_for_evidence(api, thread, langfuse.get_current_trace_id())}

    try:
        result = langfuse.run_experiment(
            name=f"{name} @ {run_metadata(cases, indexed)['commit'][:12]}", run_name=args.run_name,
            data=items, task=task, max_concurrency=1, metadata=run_metadata(cases, indexed),
            evaluators=[expected_file_cited, expected_file_consulted, make_files_exist(clone)])
        print(result.format())
    finally:
        langfuse.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
