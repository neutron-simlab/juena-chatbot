"""Run JüNA on an evaluation dataset as a Langfuse experiment: `juena eval-run`.

Development only. It signs in through `/auth/dev-login` (AUTH_DEV_BYPASS),
includes that user's chats in the evaluations (JüNA traces no one else), and
sends each question, in a new chat, through the running API exactly as the UI
would, so the run uses the real supervisor, specialists, tools and index. The
API must be `juena eval-serve`: limited to the dataset's repositories.

Before a run it checks the API's `/eval/build`: it may reach no repository
outside the dataset, run no background research, and must serve every
repository clean at the commit its search index holds, which is the commit
each question was written against. The run records that API's build and
prompts.

A question counts only when JüNA's run for it completed: an answer streamed
before a pause, a cancellation or a failure fails the item. Per question,
Langfuse then holds an experiment trace with the answer and the tool calls
JüNA made, in the same session as JüNA's own full trace, plus the scores
computed here. An LLM judge and team labels are added in Langfuse
(deploy/langfuse/LANGFUSE.md, "Evaluation").

Usage: python scripts/eval_run.py [--check] [--limit N] [--run-name NAME] [DATASET]
"""

from __future__ import annotations

import argparse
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
FIELDS = ("id", "repo", "revision", "question", "expected_file", "expected_symbol")
# The supervisor delegates to a specialist through `task`; its result is the
# specialist's own report, not something a tool read.
REPORT_TOOLS = {"task"}
EVIDENCE_WAIT_SECONDS = 180
EVIDENCE_POLL_SECONDS = 5
# A repository path with at least one directory, optionally behind JüNA's
# `/repos/<id>/` mount, and not part of a URL.
CITED_PATH = re.compile(r"(?<![\w/:.-])(?:/repos/(?P<repo>[\w.-]+)/)?(?P<path>(?:[\w.-]+/)+[\w.-]+\.\w+)")
REPOS_PATH = re.compile(r"/repos/([\w.-]+)/([^\s:'\"`,)]+)")
SEARCH_TOOLS = {"search_code_semantic", "search_docs_local"}
NUMBERED_ROW = re.compile(r"^\s*\d+(?:\.\d+)?(?:  |\t)", re.MULTILINE)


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


def check_server(build: dict[str, Any], cases: list[Case], indexed: dict[str, str]) -> list[str]:
    """Return why the API cannot run these cases, if it cannot.

    The questions are public, and so must be everything an answer can draw on:
    the API must be limited to the dataset's repositories, and may list,
    search, clone or show no other. The files the agent reads must be the
    commit its search index holds, unmodified. And it must run no background
    research: each answer is the foreground turn's.

    Args:
        build: The API's `/eval/build` report.
        cases: The dataset.
        indexed: The commit the API's search index holds, by repository.
    """

    allowed = {case.repo for case in cases}
    problems = []
    if build["scope"] != sorted(allowed):
        problems.append(f"the API's repository scope is {build['scope']}, not the dataset's "
                        "(serve it with `juena eval-serve`)")
    if build["background_research"]:
        problems.append("the API runs background research (serve it with `juena eval-serve`)")
    for name, reachable in (("catalogue", build["catalogue"]), ("configured repositories", build["clones"]),
                            ("/repos", build["repos_dir"])):
        if outside := sorted(set(reachable) - allowed):
            problems.append(f"the API's {name} includes repositories outside the dataset: {', '.join(outside)} "
                            "(serve it with `juena eval-serve`)")
    for repo in sorted(allowed):
        clone = build["clones"].get(repo)
        if repo not in build["catalogue"] or clone is None:
            problems.append(f"{repo}: the API does not serve it")
        elif clone["revision"] != indexed.get(repo):
            problems.append(f"{repo}: the API's clone is at {str(clone['revision'])[:12]}, "
                            f"the index holds {str(indexed.get(repo))[:12]}")
        elif not clone["clean"]:
            problems.append(f"{repo}: the API's clone has local changes")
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


def expected_symbol_cited(*, output: dict, expected_output: dict, **_: Any) -> Any:
    """1 when the answer names the expected function, class or subroutine, else 0.

    File paths are left out first: `MeanSquareDisplacement.py` names a file,
    not the class in it.
    """

    from langfuse import Evaluation

    suffix = re.escape(Path(expected_output["file"]).suffix)
    prose = re.sub(rf"[\w./-]*{suffix}(?!\w)", " ", CITED_PATH.sub(" ", output["answer"]))
    named = re.search(rf"(?<!\w){re.escape(expected_output['symbol'])}(?!\w)", prose)
    return Evaluation(name="expected_symbol_cited", value=float(bool(named)))


def expected_file_consulted(*, output: dict, expected_output: dict, metadata: dict, **_: Any) -> Any:
    """1 when a tool returned the expected file: a successful read, or a search or grep hit.

    A request for the file does not count; what came back does. Separates a
    retrieval failure (0) from an answer that ignored good evidence (1 here,
    0 for `expected_file_cited`). No score when JüNA's trace was incomplete.
    """

    from langfuse import Evaluation

    if not output["evidence_complete"]:
        return []
    wanted = f"{metadata['repo']}/{expected_output['file']}"
    return Evaluation(name="expected_file_consulted", value=float(wanted in output["consulted"]))


def make_files_exist(clone: Callable[[str], Path], indexed: dict[str, str]) -> Callable[..., Any]:
    """Build the evaluator that checks each cited file exists at its indexed commit.

    A cited path counts when a file at the commit ends with it, so a path given
    relative to a subdirectory is not mistaken for an invented one. A path in a
    repository the index does not hold counts as missing.
    """

    @cache
    def tree(repo: str) -> tuple[str, ...]:
        if repo not in indexed:
            return ()
        return tuple(_git(clone(repo), "ls-tree", "-r", "--name-only", indexed[repo]).stdout.splitlines())

    def cited_files_exist(*, output: dict, metadata: dict, **_: Any) -> Any:
        from langfuse import Evaluation

        cited = cited_paths(output["answer"], metadata["repo"])
        if not cited:
            return []
        missing = [f"{repo}:{path}" for repo, path in cited
                   if not any(name == path or name.endswith(f"/{path}") for name in tree(repo))]
        return Evaluation(name="cited_files_exist", value=1 - len(missing) / len(cited),
                          comment=f"missing: {', '.join(missing)}" if missing else None)

    return cited_files_exist


def _message(value: Any) -> tuple[str, str | None]:
    """A tool result's text and status; tool results arrive as serialized messages."""

    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    try:
        parsed = json.loads(text)
    except ValueError:
        return text, None
    if isinstance(parsed, dict) and isinstance(parsed.get("content"), str):
        return parsed["content"], parsed.get("status")
    return text, None


def _hits(value: Any) -> list[dict]:
    if isinstance(value, dict):
        own = [value] if "repo_id" in value and "path" in value else []
        return own + [hit for item in value.values() for hit in _hits(item)]
    if isinstance(value, list):
        return [hit for item in value for hit in _hits(item)]
    return []


def returned_files(tool: str, arguments: str, result: str, status: str | None) -> set[str]:
    """The `repo/path` files a tool call returned: read, matched or found."""

    if status == "error" or result.lstrip().startswith("Error"):
        return set()
    if tool == "read_file":
        try:
            path = json.loads(arguments).get("file_path") or ""
        except (ValueError, AttributeError):
            return set()
        found = REPOS_PATH.fullmatch(path)
        return {f"{found[1]}/{found[2]}"} if found and NUMBERED_ROW.search(result) else set()
    if tool == "grep":
        return {f"{repo}/{path}" for line in result.splitlines()
                if (found := REPOS_PATH.match(line.strip())) for repo, path in [found.groups()]}
    if tool in SEARCH_TOOLS:
        try:
            hits = _hits(json.loads(result))
        except ValueError:
            return set()
        return {f"{found[1]}/{found[2]}" for hit in hits
                if (found := REPOS_PATH.fullmatch(str(hit["path"]))) and found[1] == hit["repo_id"]}
    return set()


def juena_evidence(rows: list[dict], *, complete: bool) -> dict[str, Any]:
    """Pick JüNA's tool calls, the files they returned, and its usage from its observations.

    Each result is kept whole, so the judge sees what JüNA saw. A specialist's
    reply is kept as a `report`, so the judge can tell it from what tools read.
    """

    tools = sorted((row for row in rows if row["type"] == "TOOL"), key=lambda row: row["startTime"])
    evidence, consulted = [], set()
    for row in tools:
        arguments, _ = _message(row.get("input") or "")
        result, status = _message(row.get("output") or "")
        consulted |= returned_files(row["name"], arguments, result, status)
        kind = "report" if row["name"] in REPORT_TOOLS else "output"
        evidence.append({"tool": row["name"], "input": arguments, kind: result})
    generations = [row for row in rows if row["type"] == "GENERATION"]
    return {
        "juena_traces": sorted({row["traceId"] for row in rows}),
        "evidence_complete": complete,
        "evidence": evidence,
        "consulted": sorted(consulted),
        "models": sorted({row["model"] for row in generations if row.get("model")}),
        "model_calls": len(generations),
        "tokens": sum(int((row.get("usageDetails") or {}).get("total") or 0) for row in generations),
        "seconds": max((row.get("latency") or 0 for row in rows if row.get("isRootObservation")), default=None),
    }


def session_observations(api: httpx.Client, session: str) -> list[dict]:
    """Return every observation Langfuse holds for a session."""

    rows: list[dict] = []
    params: dict[str, Any] = {"sessionId": session, "fields": "core,basic,io,model,usage", "limit": 1000}
    while True:
        response = api.get("/v2/observations", params=params)
        response.raise_for_status()
        body = response.json()
        rows += body["data"]
        if not (cursor := body.get("meta", {}).get("cursor")):
            return rows
        params["cursor"] = cursor


def _finished(rows: list[dict]) -> bool:
    """Whether every trace among the rows has its root, which ends last, in Langfuse."""

    ended = {row["traceId"] for row in rows if row.get("isRootObservation") and row.get("endTime")}
    return bool(rows) and ended == {row["traceId"] for row in rows}


def run_outcomes(api: httpx.Client, session: str, traces: list[str]) -> dict[str, str]:
    """How each of JüNA's runs ended: the `outcome` score on each trace.

    A run that failed before it had a trace has its outcome on the session.
    """

    found = {}
    for key, params in [*((trace, {"traceId": trace}) for trace in traces), ("session", {"sessionId": session})]:
        response = api.get("/v3/scores", params=params)
        response.raise_for_status()
        for score in response.json()["data"]:
            if score["name"] == "outcome":
                found[key] = str(score["value"])
    return found


def wait_for_run(fetch: Callable[[], list[dict]], outcomes: Callable[[list[str]], dict[str, str]],
                 exclude_trace: str | None, *, wait: float = EVIDENCE_WAIT_SECONDS,
                 poll: float = EVIDENCE_POLL_SECONDS, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """Wait for JüNA's whole trace and how its run ended, then read both.

    Complete means every trace's root has arrived, every trace has its
    outcome, and, one poll later, nothing more has arrived. At the deadline
    the evidence is returned marked incomplete.
    """

    deadline = clock() + wait
    previous = None
    while True:
        rows = [row for row in fetch() if row["traceId"] != exclude_trace]
        traces = sorted({row["traceId"] for row in rows})
        ended = outcomes(traces)
        complete = _finished(rows) and len(rows) == previous and set(traces) <= ended.keys()
        # A run that failed before it had a trace leaves nothing more to wait for.
        if complete or (not rows and "session" in ended) or clock() >= deadline:
            return {**juena_evidence(rows, complete=complete), "outcomes": ended}
        previous = len(rows) if _finished(rows) else None
        sleep(poll)


def unfinished(run: dict[str, Any]) -> str | None:
    """Why JüNA's run did not complete, or None. A question needs one completed turn.

    An answer streamed before a pause, a cancellation or a failure is not one.
    """

    if ended := sorted(set(run["outcomes"].values()) - {"completed"}):
        return f"JüNA's run ended {', '.join(ended)}"
    if not run["juena_traces"] or not set(run["juena_traces"]) <= run["outcomes"].keys():
        return "JüNA's run reported no outcome"
    return None


def ask(agent: Any, question: str, thread: str, read_run: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Ask one question in a new chat; return the answer and JüNA's run.

    Raises:
        RuntimeError: The run did not complete, or gave no answer.
    """

    agent.create_chat(thread, agent_id="juena", title="eval")
    answer = ""
    for frame in agent.stream(question, thread_id=thread):
        if getattr(frame, "type", None) == "ai" and frame.content:
            answer = frame.content
    run = read_run()
    if problem := unfinished(run):
        raise RuntimeError(problem)
    if not answer.strip():
        raise RuntimeError("JüNA gave no answer")
    return {"answer": answer, "chat": thread, **run}


def run_metadata(build: dict[str, Any], cases: list[Case], indexed: dict[str, str]) -> dict[str, str]:
    """What a run measured: the API's build and prompts, and the index."""

    return {
        "commit": f"{build['commit']}{'+uncommitted' if build['uncommitted'] else ''}",
        **{name: str(build[name]) for name in ("supervisor_prompt", "software_prompt", "research_prompt")},
        # One key per repository: Langfuse drops trace metadata values over 200 characters.
        **{f"index_{repo}": indexed[repo] for repo in sorted({case.repo for case in cases})},
    }


def completion_problems(requested: list[str], fetched: list[str], results: list[Any]) -> list[str]:
    """Return which requested questions did not run or did not finish.

    Args:
        requested: The dataset item ids asked for.
        fetched: The ids Langfuse returned of those.
        results: The experiment's item results; Langfuse leaves out an item whose task failed.
    """

    completed = {getattr(result.item, "id", None) for result in results if result.output is not None}
    problems = [f"{item}: not in the Langfuse dataset" for item in requested if item not in fetched]
    return problems + [f"{item}: failed, see its trace" for item in requested
                       if item in fetched and item not in completed]


def sign_in(api_url: str) -> str:
    """Return a session token for the development user."""

    from juena_core.server.identity import SESSION_COOKIE_NAME

    response = httpx.get(f"{api_url}/auth/dev-login", follow_redirects=False, timeout=30)
    token = response.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        raise SystemExit(f"{api_url}/auth/dev-login gave no session (HTTP {response.status_code}): "
                         "the evaluation needs a development API with AUTH_DEV_BYPASS=true.")
    return token


def include_in_evaluations(api_url: str, token: str) -> None:
    """Turn on "Include my chats in JüNA's evaluations" for the development user.

    JüNA traces only users who turned it on, and every question needs
    JüNA's own trace next to the experiment's.

    Args:
        api_url: The development API.
        token: The development user's session.

    Raises:
        SystemExit: The API records nothing, or refused.
    """

    from juena_core.server.identity import SESSION_COOKIE_NAME

    response = httpx.put(f"{api_url}/auth/me/evaluation", json={"sharing": True},
                         cookies={SESSION_COOKIE_NAME: token}, timeout=30)
    if response.status_code == 409:
        raise SystemExit(f"{api_url} records nothing for evaluation: start it with LANGFUSE_TRACING=true.")
    response.raise_for_status()


def _positive(text: str) -> int:
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError("must be a whole number of at least 1")
    return int(text)


def main() -> int:
    """Check the dataset and the API, upload the dataset and run the experiment."""

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", nargs="?", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--check", action="store_true", help="only check the dataset and the API")
    parser.add_argument("--limit", type=_positive, help="run only the first N questions")
    parser.add_argument("--run-name", help="name of this run in Langfuse (default: timestamped)")
    parser.add_argument("--api", default="http://127.0.0.1:8080", help="the development API")
    parser.add_argument("--langfuse", default="http://localhost:3000", help="the development Langfuse")
    args = parser.parse_args()

    from juena_core.server.identity import SESSION_COOKIE_NAME

    from juena.indexing.repo_manager import RepoManager

    cases = load_cases(args.dataset)
    clone = RepoManager().local_root
    token = sign_in(args.api)
    response = httpx.get(f"{args.api}/eval/build", cookies={SESSION_COOKIE_NAME: token}, timeout=60)
    if response.status_code == 404:
        print(f"{args.api} has no /eval/build: start it with `juena eval-serve`.", file=sys.stderr)
        return 1
    response.raise_for_status()
    build = response.json()
    # What the API's own search serves, for the dataset's repositories only: a
    # citation of any other counts as missing.
    indexed = {repo: commit for repo, commit in build["indexed"].items() if repo in {case.repo for case in cases}}
    if problems := check_cases(cases, indexed, clone) + check_server(build, cases, indexed):
        print("Cannot run:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    print(f"{len(cases)} questions match the API's index, and the API serves exactly their repositories.")
    if args.check:
        return 0
    include_in_evaluations(args.api, token)

    from langfuse import Langfuse, propagate_attributes

    from juena.clients.client import AgentClient

    load_dotenv(os.getenv("JUENA_ENV_PATH") or REPO_ROOT / ".env", override=False)
    keys = (os.getenv("LANGFUSE_PUBLIC_KEY") or "", os.getenv("LANGFUSE_SECRET_KEY") or "")
    langfuse = Langfuse(public_key=keys[0], secret_key=keys[1], base_url=args.langfuse, tracing_enabled=True)
    api = httpx.Client(base_url=f"{args.langfuse}/api/public", auth=keys, timeout=30)
    agent = AgentClient(base_url=args.api, agent="juena", timeout=600, session_token=token)

    name = args.dataset.stem
    langfuse.create_dataset(name=name, description=f"Public evaluation questions from eval/{args.dataset.name}")
    for case in cases:
        langfuse.create_dataset_item(
            dataset_name=name, id=f"{name}/{case.id}", input={"question": case.question},
            expected_output={"file": case.expected_file, "symbol": case.expected_symbol},
            metadata={"repo": case.repo, "revision": case.revision})
    requested = [f"{name}/{case.id}" for case in cases][: args.limit]
    items = sorted((item for item in langfuse.get_dataset(name).items if item.id in requested),
                   key=lambda item: requested.index(item.id))

    def task(*, item: Any, **_: Any) -> dict[str, Any]:
        thread = str(uuid.uuid4())
        # The experiment trace joins JüNA's session, so one click shows both.
        with propagate_attributes(session_id=thread):
            own = langfuse.get_current_trace_id()
            return ask(agent, item.input["question"], thread, lambda: wait_for_run(
                lambda: session_observations(api, thread), lambda traces: run_outcomes(api, thread, traces), own))

    metadata = run_metadata(build, cases, indexed)
    try:
        result = langfuse.run_experiment(
            name=f"{name} @ {metadata['commit'][:12]}", run_name=args.run_name, data=items, task=task,
            max_concurrency=1, metadata=metadata,
            evaluators=[expected_file_cited, expected_symbol_cited, expected_file_consulted,
                        make_files_exist(clone, indexed)])
        print(result.format())
    finally:
        langfuse.shutdown()
    if problems := completion_problems(requested, [item.id for item in items], result.item_results):
        print(f"Incomplete run: {len(problems)} of {len(requested)} questions have no result:",
              *problems, sep="\n  ", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
