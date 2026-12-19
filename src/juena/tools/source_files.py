"""Read the same version of a repository that JüNA indexed, even if local files changed."""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from juena.tools.repo_search import _repo_virtual_path


@dataclass(frozen=True)
class IndexedSource:
    root: Path
    repo: str
    revision: str

    def citation_path(self, file: PurePosixPath) -> str:
        return _repo_virtual_path(self.repo, str(file))

    def _git(self, *args: str) -> bytes:
        return subprocess.check_output(
            ["git", "--no-replace-objects", "--literal-pathspecs", "-C", str(self.root), *args],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )

    def file_id(self, file: PurePosixPath) -> str | None:
        """Only allow small, ordinary files. A link could point outside the repository."""
        if not file.name or file.is_absolute() or ".." in file.parts or "\x00" in str(file):
            return None
        entry = self._git("ls-tree", "-l", "-z", self.revision, "--", str(file))
        if not entry:
            return None
        mode, kind, object_id, size = entry.partition(b"\t")[0].split()
        if mode not in (b"100644", b"100755") or kind != b"blob" or int(size) > 512 * 1024:
            return None
        return object_id.decode("ascii")

    def read(self, file: PurePosixPath) -> str | None:
        """Read text directly from the commit without running any repository code."""
        object_id = self.file_id(file)
        if not object_id:
            return None
        try:
            text = self._git("cat-file", "blob", object_id).decode("utf-8-sig")
        except UnicodeDecodeError:
            return None
        return text.replace("\r\n", "\n").replace("\r", "\n")

    def find_python_files(self, question: str) -> list[PurePosixPath]:
        """Older RAG services lack the definitions table. Find top-level Python names with Git."""
        words = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", question)
        names = list(dict.fromkeys(words))[:8]
        if not names:
            return []
        pattern = rf"^(async[[:space:]]+)?(def|class)[[:space:]]+({'|'.join(names)})([^A-Za-z0-9_]|$)"
        result = subprocess.run(
            ["git", "--no-replace-objects", "-C", str(self.root), "grep", "-I", "-l", "-z",
             "-E", "-e", pattern, self.revision, "--", "*.py"],
            capture_output=True, text=True, errors="replace", timeout=5,
        )
        if result.returncode == 1:  # Git found no matches.
            return []
        result.check_returncode()
        prefix = f"{self.revision}:"
        return [PurePosixPath(path.removeprefix(prefix)) for path in result.stdout.split("\x00") if path]
