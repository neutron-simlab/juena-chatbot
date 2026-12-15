"""The evaluation runner's dataset checks and scores (scripts/eval_run.py)."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("eval_run", ROOT / "scripts/eval_run.py")
eval_run = importlib.util.module_from_spec(_spec)
sys.modules["eval_run"] = eval_run  # dataclasses look their module up there
_spec.loader.exec_module(eval_run)


def _repo(tmp_path: Path, files: dict[str, str]) -> tuple[Path, str]:
    clone = tmp_path / "clone"
    clone.mkdir()
    for name, text in files.items():
        (clone / name).parent.mkdir(parents=True, exist_ok=True)
        (clone / name).write_text(text)
    git = ["git", "-C", str(clone), "-c", "user.name=t", "-c", "user.email=t@example.org"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "seed"], check=True)
    return clone, subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def _case(**changes: str) -> eval_run.Case:
    fields = {"id": "c", "repo": "r", "revision": "0" * 40, "question": "q?",
              "expected_file": "pkg/models/mod.py", "expected_symbol": "thing"}
    return eval_run.Case(**{**fields, **changes})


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
    score = eval_run.expected_file_cited(output={"answer": answer}, expected_output={"file": "pkg/models/mod.py"},
                                         metadata={"repo": "r"})
    assert (score.name, score.value) == ("expected_file_cited", value)


def test_cited_files_must_exist_at_the_indexed_commit(tmp_path: Path) -> None:
    clone, head = _repo(tmp_path, {"pkg/models/mod.py": "x\n"})
    score = eval_run.make_files_exist(lambda repo: clone)
    metadata = {"repo": "r", "revision": head}
    result = score(output={"answer": "See models/mod.py and pkg/invented.py."}, metadata=metadata)
    assert (result.value, result.comment) == (0.5, "missing: r:pkg/invented.py")
    assert score(output={"answer": "No paths here."}, metadata=metadata) == []


def test_evidence_is_juenas_tool_calls_in_order() -> None:
    rows = [
        {"traceId": "experiment", "type": "TOOL", "name": "own", "startTime": "1"},
        {"traceId": "t1", "type": "TOOL", "name": "read_file", "startTime": "3",
         "input": '{"path": "/repos/r/pkg/models/mod.py"}', "output": "x" * 5000},
        {"traceId": "t1", "type": "TOOL", "name": "grep", "startTime": "2",
         "input": '{"pattern": "thing"}', "output": json.dumps({"content": "pkg/models/mod.py:1", "type": "tool"})},
        {"traceId": "t1", "type": "GENERATION", "name": "ChatOpenAI", "startTime": "1", "model": "m1"},
        {"traceId": "t2", "type": "CHAIN", "name": "model", "startTime": "4"},
    ]
    found = eval_run.juena_evidence(rows, "experiment")
    assert found["juena_traces"] == ["t1", "t2"]
    assert found["models"] == ["m1"]
    assert [step["tool"] for step in found["evidence"]] == ["grep", "read_file"]
    assert found["evidence"][0]["output"] == "pkg/models/mod.py:1"
    assert found["evidence"][1]["output"] == "x" * eval_run.EVIDENCE_CHARS + " […]"


def test_consulting_the_expected_file_is_scored_only_with_a_trace() -> None:
    expected = {"file": "pkg/models/mod.py"}
    steps = [{"tool": "read_file", "input": '{"path": "/repos/r/pkg/models/mod.py"}', "output": "x"}]
    assert eval_run.expected_file_consulted(output={"juena_traces": [], "evidence": []},
                                            expected_output=expected) == []
    assert eval_run.expected_file_consulted(output={"juena_traces": ["t"], "evidence": steps},
                                            expected_output=expected).value == 1.0
    assert eval_run.expected_file_consulted(output={"juena_traces": ["t"], "evidence": []},
                                            expected_output=expected).value == 0.0
