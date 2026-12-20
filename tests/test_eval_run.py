"""The evaluation runner's checks and scores (scripts/eval_run.py)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("eval_run", ROOT / "scripts/eval_run.py")
eval_run = importlib.util.module_from_spec(_spec)
sys.modules["eval_run"] = eval_run  # dataclasses look their module up there
_spec.loader.exec_module(eval_run)

EXPECTED = {"file": "pkg/models/mod.py", "symbol": "thing"}
MARKER = "internal-marker-7f3a"


def _git(clone: Path, *args: str) -> str:
    git = ["git", "-C", str(clone), "-c", "user.name=t", "-c", "user.email=t@example.org"]
    return subprocess.run([*git, *args], capture_output=True, text=True, check=True).stdout.strip()


def _commit(clone: Path, files: dict[str, str]) -> str:
    for name, text in files.items():
        (clone / name).parent.mkdir(parents=True, exist_ok=True)
        (clone / name).write_text(text)
    _git(clone, "add", ".")
    _git(clone, "commit", "-qm", "change")
    return _git(clone, "rev-parse", "HEAD")


def _repo(tmp_path: Path, files: dict[str, str]) -> tuple[Path, str]:
    clone = tmp_path / "clone"
    clone.mkdir()
    _git(clone, "init", "-q")
    return clone, _commit(clone, files)


def _case(**changes: str) -> eval_run.Case:
    fields = {"id": "c", "repo": "r", "revision": "0" * 40, "question": "q?",
              "expected_file": EXPECTED["file"], "expected_symbol": EXPECTED["symbol"]}
    return eval_run.Case(**{**fields, **changes})


def _tool(name: str, arguments: dict, result: str, *, status: str = "success", trace: str = "t1",
          start: str = "2") -> dict:
    """A TOOL observation as Langfuse returns it: the result is a serialized ToolMessage."""

    return {"traceId": trace, "type": "TOOL", "name": name, "startTime": start, "input": json.dumps(arguments),
            "output": json.dumps({"content": result, "type": "tool", "status": status})}


def _root(trace: str = "t1", latency: float = 12.5) -> dict:
    return {"traceId": trace, "type": "CHAIN", "name": "juena", "startTime": "0", "isRootObservation": True,
            "endTime": "9", "latency": latency}


READ_OK = "1  def thing():\n2      pass"
READ_FAILED = "Error: File '/repos/r/pkg/models/mod.py' not found"


def _score(evaluator, answer: str, rows: list[dict], complete: bool = True):
    output = {"answer": answer, **eval_run.juena_evidence(rows, complete=complete)}
    return evaluator(output=output, expected_output=EXPECTED, metadata={"repo": "r"})


# --------------------------------------------------------------------------- #
# The dataset
# --------------------------------------------------------------------------- #


def test_the_dataset_asks_about_public_indexed_repositories() -> None:
    cases = eval_run.load_cases(eval_run.DEFAULT_DATASET)
    assert len(cases) == 20
    configured = {repo["id"]: repo["source"]["url"]
                  for repo in yaml.safe_load((ROOT / "config/repositories.yaml").read_text())["repositories"]}
    for case in cases:
        assert re.fullmatch(r"[0-9a-f]{40}", case.revision), case.id
        # Public questions only: the evaluation never holds internal code.
        assert configured[case.repo].startswith(("https://github.com/", "https://gitlab.com/")), case.id


@pytest.mark.parametrize("line", [
    {"id": "a", "repo": "r", "revision": "x", "question": "q", "expected_file": "f"},
    {"id": "a", "repo": "r", "revision": "x", "question": "q", "expected_file": "f", "expected_symbol": "s",
     "extra": "no"},
    {"id": "a", "repo": "r", "revision": "x", "question": "", "expected_file": "f", "expected_symbol": "s"},
])
def test_a_malformed_case_is_refused(tmp_path: Path, line: dict) -> None:
    path = tmp_path / "d.jsonl"
    path.write_text(json.dumps(line) + "\n")
    with pytest.raises(ValueError, match="needs exactly the fields"):
        eval_run.load_cases(path)


def test_repeated_ids_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    path.write_text((json.dumps(vars(_case())) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate ids"):
        eval_run.load_cases(path)


def test_cases_are_checked_against_the_index_and_the_clone(tmp_path: Path) -> None:
    clone, head = _repo(tmp_path, {"pkg/models/mod.py": "def thing():\n    pass\n"})
    cases = [_case(id="good", revision=head), _case(id="moved", revision="1" * 40),
             _case(id="gone", revision=head, expected_file="pkg/nope.py"),
             _case(id="renamed", revision=head, expected_symbol="thing2")]
    problems = eval_run.check_cases(cases, {"r": head}, lambda repo: clone)
    assert problems == [
        f"moved: written against r@111111111111, the index holds {head[:12]}",
        f"gone: pkg/nope.py does not exist at {head[:12]}",
        "renamed: thing2 is not in pkg/models/mod.py",
    ]


@pytest.mark.parametrize("text", ["0", "-1", "two", ""])
def test_the_limit_must_be_a_positive_number(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        eval_run._positive(text)
    assert eval_run._positive("2") == 2


# --------------------------------------------------------------------------- #
# The API: only the dataset's repositories, clean, at the indexed commit
# --------------------------------------------------------------------------- #


def _build(**changes) -> dict:
    build = {"commit": "c" * 40, "uncommitted": False, "supervisor_prompt": "s1", "software_prompt": "w1",
             "research_prompt": "r1", "scope": ["r"], "background_research": False, "catalogue": ["r"],
             "indexed": {"r": "a" * 40}, "repos_dir": ["r"], "clones": {"r": {"revision": "a" * 40, "clean": True}}}
    return {**build, **changes}


@pytest.mark.parametrize(("changes", "problem"), [
    ({}, None),
    ({"catalogue": ["r", MARKER]}, f"catalogue includes repositories outside the dataset: {MARKER}"),
    ({"repos_dir": ["r", MARKER]}, f"/repos includes repositories outside the dataset: {MARKER}"),
    ({"clones": {"r": {"revision": "a" * 40, "clean": True}, MARKER: {"revision": "f" * 40, "clean": True}}},
     f"configured repositories includes repositories outside the dataset: {MARKER}"),
    ({"catalogue": []}, "r: the API does not serve it"),
    ({"clones": {"r": {"revision": "b" * 40, "clean": True}}}, "r: the API's clone is at bbbbbbbbbbbb"),
    ({"clones": {"r": {"revision": "a" * 40, "clean": False}}}, "r: the API's clone has local changes"),
    ({"scope": None}, "the API's repository scope is None"),
    ({"scope": ["r", MARKER]}, "the API's repository scope is"),
    ({"background_research": True}, "the API runs background research"),
])
def test_the_api_must_reach_only_the_dataset_at_the_indexed_commit(changes: dict, problem: str | None) -> None:
    problems = eval_run.check_server(_build(**changes), [_case()], {"r": "a" * 40})
    if problem is None:
        assert problems == []
    else:
        assert len(problems) == 1 and problem in problems[0]


def test_the_apis_own_index_must_hold_the_dataset_revision(tmp_path: Path) -> None:
    """The runner checks against what the API searches, not an index of its own."""

    clone, head = _repo(tmp_path, {"pkg/models/mod.py": "def thing():\n    pass\n"})
    served = _build(indexed={"r": "b" * 40}, clones={"r": {"revision": "b" * 40, "clean": True}})
    problems = eval_run.check_cases([_case(revision=head)], served["indexed"], lambda repo: clone)
    assert problems == [f"c: written against r@{head[:12]}, the index holds bbbbbbbbbbbb"]


def test_a_run_records_the_apis_prompts_not_the_runners() -> None:
    build = _build(uncommitted=True, software_prompt="served-hash")
    metadata = eval_run.run_metadata(build, [_case()], {"r": "a" * 40})
    assert metadata["commit"] == "c" * 40 + "+uncommitted"
    assert metadata["software_prompt"] == "served-hash"
    assert metadata["index_r"] == "a" * 40


# --------------------------------------------------------------------------- #
# Scores
# --------------------------------------------------------------------------- #


def test_cited_paths_skip_urls_and_repeats() -> None:
    answer = ("See `/repos/other/src/a.py` and pkg/models/mod.py (also pkg/models/mod.py), "
              "not https://github.com/o/r/blob/main/pkg/models/mod.py or mod.py alone.")
    assert eval_run.cited_paths(answer, "r") == [("other", "src/a.py"), ("r", "pkg/models/mod.py")]


@pytest.mark.parametrize(("answer", "value"), [
    ("It is in `pkg/models/mod.py`.", 1.0),
    ("It is in `/repos/r/pkg/models/mod.py`.", 1.0),
    ("It is in models/mod.py.", 1.0),  # relative to a subdirectory
    ("It is in `/repos/other/pkg/models/mod.py`.", 0.0),
    ("It is in mod.py.", 0.0),
])
def test_the_expected_file_must_be_cited(answer: str, value: float) -> None:
    score = eval_run.expected_file_cited(output={"answer": answer}, expected_output=EXPECTED, metadata={"repo": "r"})
    assert (score.name, score.value) == ("expected_file_cited", value)


@pytest.mark.parametrize(("answer", "value"), [
    ("`thing()` in pkg/models/mod.py.", 1.0),
    ("`thing2()` in pkg/models/mod.py.", 0.0),
    ("`do_thing()` in pkg/models/mod.py.", 0.0),
])
def test_the_expected_symbol_must_be_named(answer: str, value: float) -> None:
    score = eval_run.expected_symbol_cited(output={"answer": answer}, expected_output=EXPECTED)
    assert (score.name, score.value) == ("expected_symbol_cited", value)


JOB = {"file": "MDANSE/Src/MDANSE/Framework/Jobs/MeanSquareDisplacement.py", "symbol": "MeanSquareDisplacement"}


@pytest.mark.parametrize(("answer", "file", "symbol"), [
    # The review's case: the right file, a fabricated function.
    ("It is `compute_msd()` in `MDANSE/Src/MDANSE/Framework/Jobs/MeanSquareDisplacement.py`.", 1.0, 0.0),
    ("It is `compute_msd()` in `Jobs/MeanSquareDisplacement.py`.", 1.0, 0.0),
    ("It is `compute_msd()` in MeanSquareDisplacement.py.", 0.0, 0.0),
    ("The `MeanSquareDisplacement` class in `Framework/Jobs/MeanSquareDisplacement.py`.", 1.0, 1.0),
])
def test_a_file_named_after_the_symbol_earns_only_file_credit(answer: str, file: float, symbol: float) -> None:
    output = {"answer": answer}
    cited = eval_run.expected_file_cited(output=output, expected_output=JOB, metadata={"repo": "mdanse"})
    named = eval_run.expected_symbol_cited(output=output, expected_output=JOB)
    assert (cited.value, named.value) == (file, symbol)


def test_cited_files_must_exist_at_the_indexed_commit(tmp_path: Path) -> None:
    clone, indexed = _repo(tmp_path, {"pkg/models/mod.py": "x\n"})
    _commit(clone, {"pkg/added_later.py": "x\n"})  # the clone moved on after indexing
    score = eval_run.make_files_exist(lambda repo: clone, {"r": indexed})
    result = score(output={"answer": "See models/mod.py and pkg/added_later.py."}, metadata={"repo": "r"})
    assert (result.value, result.comment) == (0.5, "missing: r:pkg/added_later.py")
    # A repository outside the index has no files to cite.
    result = score(output={"answer": f"See /repos/{MARKER}/pkg/models/mod.py."}, metadata={"repo": "r"})
    assert (result.value, result.comment) == (0.0, f"missing: {MARKER}:pkg/models/mod.py")
    assert score(output={"answer": "No paths here."}, metadata={"repo": "r"}) == []


@pytest.mark.parametrize(("rows", "value"), [
    ([_tool("read_file", {"file_path": "/repos/r/pkg/models/mod.py"}, READ_OK)], 1.0),
    ([_tool("read_file", {"file_path": "/repos/r/pkg/models/mod.py"}, READ_FAILED)], 0.0),
    ([_tool("read_file", {"file_path": "/repos/r/pkg/models/mod.py"}, READ_OK, status="error")], 0.0),
    ([_tool("read_file", {"file_path": "/repos/other/pkg/models/mod.py"}, READ_OK)], 0.0),
    ([_tool("grep", {"pattern": "thing"}, "/repos/r/pkg/models/mod.py:\n  1: def thing():")], 1.0),
    ([_tool("grep", {"pattern": "thing", "path": "/repos/r/pkg/models/mod.py"}, "No matches found")], 0.0),
    ([_tool("search_code_semantic", {"query": "thing"},
            json.dumps({"results": [{"repo_id": "r", "path": "/repos/r/pkg/models/mod.py"}]}))], 1.0),
    ([_tool("search_code_semantic", {"query": "thing"},
            json.dumps({"results": [{"repo_id": "other", "path": "/repos/r/pkg/models/mod.py"}]}))], 0.0),
    ([], 0.0),
])
def test_consulting_counts_what_a_tool_returned_not_what_it_asked_for(rows: list[dict], value: float) -> None:
    score = _score(eval_run.expected_file_consulted, "", [_root(), *rows])
    assert (score.name, score.value) == ("expected_file_consulted", value)


def test_an_invented_answer_after_a_failed_read_scores_as_such() -> None:
    """The review's case: a fabricated function, named after the file could not be read."""

    rows = [_root(), _tool("read_file", {"file_path": "/repos/r/pkg/models/mod.py"}, READ_FAILED)]
    answer = "The function is `compute_model()` in `pkg/models/mod.py`."
    assert _score(eval_run.expected_file_cited, answer, rows).value == 1.0
    assert _score(eval_run.expected_symbol_cited, answer, rows).value == 0.0
    assert _score(eval_run.expected_file_consulted, answer, rows).value == 0.0


def test_the_judge_gets_each_result_whole() -> None:
    """A line deep in a long search result stays in the evidence the judge reads."""

    listing = "\n".join(f"/repos/r/pkg/other{n}.py:\n  1: thing" for n in range(400))
    result = listing + "\n/repos/r/pkg/models/mod.py:\n  1: from scipy.special import gammaln"
    found = eval_run.juena_evidence([_root(), _tool("grep", {"pattern": "thing"}, result)], complete=True)
    assert found["evidence"][0]["output"] == result
    assert "r/pkg/models/mod.py" in found["consulted"]


def test_a_specialists_reply_is_a_report_not_tool_output() -> None:
    rows = [_root(), _tool("task", {"description": "Find it"}, "It is `f()` in pkg/models/mod.py.", start="1"),
            _tool("read_file", {"file_path": "/repos/r/pkg/models/mod.py"}, READ_OK, start="2")]
    report, read = eval_run.juena_evidence(rows, complete=True)["evidence"]
    assert report == {"tool": "task", "input": json.dumps({"description": "Find it"}),
                      "report": "It is `f()` in pkg/models/mod.py."}
    assert set(read) == {"tool", "input", "output"}


def test_an_incomplete_trace_leaves_consulting_unscored() -> None:
    rows = [_tool("read_file", {"file_path": "/repos/r/pkg/models/mod.py"}, READ_OK)]
    assert _score(eval_run.expected_file_consulted, "", rows, complete=False) == []


# --------------------------------------------------------------------------- #
# Reading JüNA's trace
# --------------------------------------------------------------------------- #


def test_evidence_is_juenas_tool_calls_in_order_with_its_usage() -> None:
    rows = [
        _root(latency=12.5),
        _tool("read_file", {"file_path": "/repos/r/pkg/models/mod.py"}, "x" * 5000, start="3"),
        _tool("grep", {"pattern": "thing"}, "/repos/r/pkg/models/mod.py", start="2"),
        {"traceId": "t1", "type": "GENERATION", "name": "ChatOpenAI", "startTime": "1", "model": "m1",
         "usageDetails": {"input": 90, "output": 10, "total": 100}},
        {"traceId": "t2", "type": "GENERATION", "name": "ChatOpenAI", "startTime": "4", "model": "m2",
         "usageDetails": {"input": 40, "output": 2, "total": 42}},
    ]
    found = eval_run.juena_evidence(rows, complete=True)
    assert found["juena_traces"] == ["t1", "t2"]
    assert (found["models"], found["model_calls"], found["tokens"], found["seconds"]) == (["m1", "m2"], 2, 142, 12.5)
    assert [step["tool"] for step in found["evidence"]] == ["grep", "read_file"]
    assert found["evidence"][1]["output"] == "x" * 5000


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _polls(*results):
    """A fetch that returns each result in turn, then the last one."""

    remaining = list(results)

    def fetch(*_):
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    return fetch


def test_a_late_tool_result_and_outcome_are_waited_for() -> None:
    """Two equal polls before JüNA's run has ended are not the end of it."""

    grep = _tool("grep", {"pattern": "thing"}, "No matches found")
    read = _tool("read_file", {"file_path": "/repos/r/pkg/models/mod.py"}, READ_OK, start="3")
    own = {"traceId": "experiment", "type": "SPAN", "name": "task", "startTime": "0"}
    rows = _polls([own, grep], [own, grep], [own, grep, read, _root()])
    outcomes = _polls({}, {}, {}, {}, {"t1": "completed"})
    clock = _Clock()
    found = eval_run.wait_for_run(rows, outcomes, "experiment", wait=60, poll=5, sleep=clock.sleep, clock=clock)
    assert found["evidence_complete"] is True
    assert (found["juena_traces"], found["outcomes"]) == (["t1"], {"t1": "completed"})
    assert found["consulted"] == ["r/pkg/models/mod.py"]


def test_a_trace_that_never_ends_is_marked_incomplete() -> None:
    clock = _Clock()
    rows = [_tool("grep", {"pattern": "thing"}, "No matches found")]
    found = eval_run.wait_for_run(lambda: rows, lambda traces: {}, None, wait=60, poll=5,
                                  sleep=clock.sleep, clock=clock)
    assert found["evidence_complete"] is False
    assert clock.now == 60


def test_a_run_that_failed_before_its_trace_is_not_waited_for() -> None:
    clock = _Clock()
    found = eval_run.wait_for_run(list, lambda traces: {"session": "provider_failed"}, None, wait=60,
                                  poll=5, sleep=clock.sleep, clock=clock)
    assert (found["outcomes"], clock.now) == ({"session": "provider_failed"}, 0)


class _Agent:
    """A chat that streams `frames`, then ends."""

    def __init__(self, *frames) -> None:
        self.frames = frames

    def create_chat(self, *_, **__) -> None:
        pass

    def stream(self, *_, **__):
        yield from self.frames


INTERIM = SimpleNamespace(type="ai", content="Let me look at the repository first.")
FINAL = SimpleNamespace(type="ai", content="`thing()` in pkg/models/mod.py.")


def _run(outcomes: dict[str, str], traces=("t1",)) -> dict:
    return {"juena_traces": list(traces), "outcomes": outcomes, "evidence_complete": True}


def test_a_completed_run_gives_its_last_answer() -> None:
    found = eval_run.ask(_Agent(INTERIM, FINAL), "q?", "chat", lambda: _run({"t1": "completed"}))
    assert (found["answer"], found["chat"]) == (FINAL.content, "chat")


@pytest.mark.parametrize(("frames", "outcomes", "problem"), [
    # Paused for approval after an interim message.
    ((INTERIM, {"type": "approval_required", "interrupt_id": "i"}), {"t1": "awaiting_approval"},
     "ended awaiting_approval"),
    ((INTERIM, {"type": "clarification_required", "interrupt_id": "i"}), {"t1": "awaiting_answer"},
     "ended awaiting_answer"),
    ((INTERIM,), {"t1": "cancelled"}, "ended cancelled"),
    ((INTERIM,), {"t1": "failed"}, "ended failed"),
    ((INTERIM,), {"t1": "provider_failed"}, "ended provider_failed"),
    # The stream ended before its final frame, and no outcome ever arrived.
    ((INTERIM,), {}, "reported no outcome"),
    # A run that failed before it had a trace reports on the session.
    ((), {"session": "provider_failed"}, "ended provider_failed"),
])
def test_only_a_completed_run_counts(frames: tuple, outcomes: dict, problem: str) -> None:
    traces = ("t1",) if frames else ()
    with pytest.raises(RuntimeError, match=problem):
        eval_run.ask(_Agent(*frames), "q?", "chat", lambda: _run(outcomes, traces))


def test_a_second_run_in_the_chat_must_also_complete() -> None:
    with pytest.raises(RuntimeError, match="ended cancelled"):
        eval_run.ask(_Agent(FINAL), "q?", "chat",
                     lambda: _run({"t1": "completed", "t2": "cancelled"}, ("t1", "t2")))


def test_outcomes_are_read_per_trace_and_for_the_session() -> None:
    asked = []

    class Api:
        def get(self, path, params):
            asked.append((path, params))
            score = {"traceId": "t1"}.items() <= params.items()
            data = [{"name": "outcome", "value": "completed"}, {"name": "server_first_answer_seconds",
                                                                "value": 3.0}] if score else []
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"data": data})

    assert eval_run.run_outcomes(Api(), "chat", ["t1", "t2"]) == {"t1": "completed"}
    assert asked == [("/v3/scores", {"traceId": "t1"}), ("/v3/scores", {"traceId": "t2"}),
                     ("/v3/scores", {"sessionId": "chat"})]


# --------------------------------------------------------------------------- #
# Run completion
# --------------------------------------------------------------------------- #


def test_one_failed_chat_out_of_two_is_reported() -> None:
    """Through the SDK's own runner, which leaves a failed item out of its results."""

    from langfuse import Langfuse

    def task(*, item, **_):
        if item.id == "d/second":
            raise RuntimeError("JüNA gave no answer")
        return {"answer": "ok"}

    items = [SimpleNamespace(id=f"d/{name}", input={"question": name}, expected_output=None, metadata=None)
             for name in ("first", "second")]
    langfuse = Langfuse(public_key="pk-lf-" + "test", secret_key="sk-lf-" + "test",
                        base_url="http://127.0.0.1:9", tracing_enabled=False)
    result = langfuse.run_experiment(name="t", data=items, task=task)
    requested = ["d/first", "d/second", "d/third"]
    assert eval_run.completion_problems(requested, ["d/first", "d/second"], result.item_results) == [
        "d/third: not in the Langfuse dataset",
        "d/second: failed, see its trace",
    ]
    assert eval_run.completion_problems(requested[:1], requested[:1], result.item_results) == []


@pytest.mark.parametrize(("status", "refused"), [(200, None), (409, "LANGFUSE_TRACING=true")])
def test_the_run_includes_its_user_in_the_evaluations(monkeypatch, status: int, refused: str | None) -> None:
    """Sent as a script, without an Origin: core's browser guard lets that through."""
    import httpx

    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json={"available": True, "sharing": True, "since": "2026-12-21T00:00:00+00:00"})

    def put(url: str, **kwargs):
        with httpx.Client(transport=httpx.MockTransport(answer)) as client:
            return client.put(url, **kwargs)

    monkeypatch.setattr(eval_run.httpx, "put", put)
    if refused:
        with pytest.raises(SystemExit, match=refused):
            eval_run.include_in_evaluations("http://127.0.0.1:8080", "session-token")
    else:
        eval_run.include_in_evaluations("http://127.0.0.1:8080", "session-token")
    [request] = seen
    assert str(request.url) == "http://127.0.0.1:8080/auth/me/evaluation"
    assert json.loads(request.content) == {"sharing": True}
    assert "origin" not in request.headers
    assert "session-token" in request.headers["cookie"]
