"""What a development API reports to `juena eval-run` (src/juena/server/eval_endpoints.py)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from juena.indexing.repo_config import RepoConfig, RepoSource
from juena.indexing.repo_manager import RepoManager
from juena.server import eval_endpoints, service


def _clone(path: Path) -> str:
    git = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.org"]
    path.mkdir(parents=True)
    subprocess.run([*git, "init", "-q"], check=True)
    (path / "a.py").write_text("x\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "seed"], check=True)
    return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def test_the_build_reports_everything_the_agent_can_reach(tmp_path: Path, monkeypatch) -> None:
    cache = tmp_path / "repos"
    head = _clone(cache / "public")
    (cache / "leftover").mkdir()  # a directory /repos would show, configured or not
    (cache / "public" / "a.py").write_text("changed\n")
    monkeypatch.setenv("REPO_CACHE_DIR", str(cache))
    monkeypatch.setenv("REPO_SCOPE", "public")
    configs = [RepoConfig(id="public", name="public", source=RepoSource(url="https://github.com/o/public"))]
    monkeypatch.setattr(eval_endpoints, "RepoManager", lambda: RepoManager(configs))
    index = SimpleNamespace(catalogue=lambda: [{"repo_id": "public", "chunks": 1}],
                            indexed_revisions=lambda: {"public": "a" * 40})
    monkeypatch.setattr(eval_endpoints, "build_search_index", lambda: index)
    monkeypatch.setattr(eval_endpoints.global_config, "BACKGROUND_RESEARCH", False)

    report = eval_endpoints.build(user=None)

    assert {"commit", "uncommitted", "supervisor_prompt", "software_prompt", "research_prompt"} <= set(report)
    assert all(len(report[name]) == 12 for name in eval_endpoints.PROMPTS)
    assert report["scope"] == ["public"]
    assert report["background_research"] is False
    assert report["catalogue"] == ["public"]
    # What the serving search holds, which the clone must match.
    assert report["indexed"] == {"public": "a" * 40}
    assert report["repos_dir"] == ["leftover", "public"]
    assert report["clones"] == {"public": {"revision": head, "clean": False}}


@pytest.mark.parametrize(("bypass", "served"), [(True, True), (False, False)])
def test_only_a_development_api_serves_it(monkeypatch, bypass: bool, served: bool) -> None:
    monkeypatch.setattr(service.global_config, "AUTH_DEV_BYPASS", bypass)
    assert (eval_endpoints.router in service._development_routers()) is served
