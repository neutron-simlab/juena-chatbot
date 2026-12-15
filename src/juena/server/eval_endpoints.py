"""What a development API serves, so `juena eval-run` can check it before a run.

Registered only when AUTH_DEV_BYPASS is on, which only development allows. A run
records this API's build and prompts, not the runner's checkout, and refuses to
start when the API can reach a repository outside the evaluation dataset or
serves a clone other than the indexed commit.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends
from juena_core.agents.specialist_runtime import load_markdown
from juena_core.server.identity import Principal

from juena.core.config import global_config
from juena.core.paths import repo_root
from juena.indexing.rag_index import build_search_index
from juena.indexing.repo_config import repository_scope
from juena.indexing.repo_manager import RepoManager
from juena.server.auth.principal import session_principal

router = APIRouter(prefix="/eval", tags=["evaluation"])

PROMPTS = {
    "supervisor_prompt": ("juena.agents", "SUPERVISOR.md"),
    "software_prompt": ("juena.agents.specialists.software", "AGENT.md"),
    "research_prompt": ("juena.agents.specialists.neutron_research", "AGENT.md"),
}


def _git(path: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _started_with() -> dict[str, Any]:
    """The code and prompts this process loaded. Prompts load once, at startup."""

    root = repo_root()
    commit = _git(root, "rev-parse", "HEAD")
    return {
        "commit": commit or os.getenv("JUENA_RELEASE") or None,
        "uncommitted": bool(_git(root, "status", "--porcelain", "--", "src")) if commit else None,
        **{name: hashlib.sha256(load_markdown(*source).encode()).hexdigest()[:12]
           for name, source in PROMPTS.items()},
    }


STARTED_WITH = _started_with()


@router.get("/build")
def build(user: Principal = Depends(session_principal)) -> dict[str, Any]:
    """Report the build, the prompts and every repository the agent can reach.

    Args:
        user: The signed-in user; any user of a development API may ask.

    Returns:
        The build and prompt hashes; the scope; whether background research
        runs; the catalogue the agent lists and the commit its search index
        holds per repository; the directories `/repos` shows; and each
        configured clone's commit and whether its working tree is clean.
    """

    manager = RepoManager()
    cache = manager.cache_dir
    index = build_search_index()
    return {
        **STARTED_WITH,
        "scope": sorted(repository_scope() or []) or None,
        "background_research": global_config.BACKGROUND_RESEARCH,
        "catalogue": sorted(entry["repo_id"] for entry in index.catalogue()),
        "indexed": index.indexed_revisions(),
        "repos_dir": sorted(path.name for path in cache.iterdir() if path.is_dir()) if cache.is_dir() else [],
        "clones": {
            repo: {"revision": _git(manager.local_root(repo), "rev-parse", "HEAD"),
                   "clean": _git(manager.local_root(repo), "status", "--porcelain") == ""}
            for repo in manager.repo_ids
        },
    }
