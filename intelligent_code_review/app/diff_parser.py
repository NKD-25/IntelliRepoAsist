"""Unified diff parser.

Turns a standard `git diff` / GitHub PR unified diff into structured
`FileChange` objects. Each file captures hunks, the full per-file new and
old contents (reconstructed so static analyzers can run on actual code),
and summary metrics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

# Header lines look like: diff --git a/foo.py b/foo.py
_FILE_HEADER_RE = re.compile(r"^diff --git\s+a/(?P<old>\S+)\s+b/(?P<new>\S+)")

# +++ b/foo.py   or    --- a/foo.py
_OLD_NAME_RE = re.compile(r"^---\s+(?:a/)?(?P<name>.*)$")
_NEW_NAME_RE = re.compile(r"^\+\+\+\s+(?:b/)?(?P<name>.*)$")

# @@ -start,count +start,count @@
_HUNK_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")

# Binary files and other pseudo-diffs we cannot analyze as code.
_SKIP_MARKERS = ("Binary files", "===", "only in", "GIT binary patch")


@dataclass
class Hunk:
    """A single diff hunk with position metadata."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    old_lines: list[str] = field(default_factory=list)
    new_lines: list[str] = field(default_factory=list)


@dataclass
class FileChange:
    """Structured representation of a changed file."""

    old_path: str
    new_path: str
    is_new_file: bool = False
    is_deleted_file: bool = False
    is_binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)

    # -- derived values (populated lazily) -------------------------------
    _old_lines: list[str] = field(default_factory=list, repr=False)
    _new_lines: list[str] = field(default_factory=list, repr=False)

    @property
    def path(self) -> str:
        """The effective path used for reporting (the new path)."""
        return self.new_path or self.old_path

    @property
    def lines_added(self) -> int:
        """Total number of added lines across all hunks."""
        return sum(
            1 for hunk in self.hunks for line in hunk.new_lines if line.startswith("+")
        )

    @property
    def lines_deleted(self) -> int:
        """Total number of deleted lines across all hunks."""
        return sum(
            1
            for hunk in self.hunks
            for line in hunk.old_lines
            if line.startswith("-") and not line.startswith("---")
        )

    @property
    def hunk_count(self) -> int:
        """Number of hunks in this file."""
        return len(self.hunks)

    def old_content(self) -> str:
        """Reconstruct the old file content (without +/- markers)."""
        if self._old_lines:
            return "\n".join(self._old_lines)
        lines: list[str] = []
        for hunk in self.hunks:
            for line in hunk.old_lines:
                if line.startswith("+"):
                    continue
                lines.append(line[1:] if line.startswith(("-", " ")) else line)
        self._old_lines = lines
        return "\n".join(lines)

    def new_content(self) -> str:
        """Reconstruct the new file content (without +/- markers).

        Context lines carry a leading space marker in a unified diff; it is
        stripped here (along with '+' on additions) so the reconstructed
        source parses cleanly with correct indentation.
        """
        if self._new_lines:
            return "\n".join(self._new_lines)
        lines: list[str] = []
        for hunk in self.hunks:
            for line in hunk.new_lines:
                if line.startswith("-"):
                    continue
                lines.append(line[1:] if line.startswith(("+", " ")) else line)
        self._new_lines = lines
        return "\n".join(lines)

    @property
    def has_new_lines(self) -> bool:
        """True if the file has at least one added line."""
        return self.lines_added > 0


def strip_leading_plus(line: str) -> str:
    """Remove one leading '+' or '-' diff marker if present."""
    if line.startswith(("+", "-")):
        return line[1:]
    return line


def parse_diff(diff: str) -> list[FileChange]:
    """Parse a unified diff string into a list of FileChange objects.

    Args:
        diff: Raw unified diff text (e.g. from ``git diff`` or the GitHub
            `.diff` endpoint).

    Returns:
        A list of ``FileChange`` objects. Empty list when ``diff`` is empty
        or contains only metadata.

    Raises:
        ValueError: If the diff cannot be parsed (e.g. malformed header).
    """
    files: list[FileChange] = []
    current: FileChange | None = None
    current_hunk: Hunk | None = None

    for raw_line in diff.splitlines():
        line = raw_line.rstrip()

        if not line.strip():
            continue

        # -- New file section -------------------------------------------
        file_header = _FILE_HEADER_RE.match(line)
        if file_header:
            old_path = file_header.group("old")
            new_path = file_header.group("new")
            current = FileChange(
                old_path=old_path,
                new_path=new_path,
            )
            files.append(current)
            current_hunk = None
            continue

        if current is None:
            # Lines before the first diff --git are ignored (commit metadata).
            continue

        # -- Rename / mode / index metadata ------------------------------
        if line.startswith(("index ", "new file mode", "deleted file mode", "old mode",
                           "new mode", "similarity index", "rename from", "rename to")):
            if "new file mode" in line:
                current.is_new_file = True
            if "deleted file mode" in line:
                current.is_deleted_file = True
            continue

        if line.startswith("Binary files"):
            current.is_binary = True
            continue

        if line.startswith("+++"):
            match = _NEW_NAME_RE.match(line)
            if match and match.group("name"):
                current.new_path = match.group("name")
            continue

        if line.startswith("---"):
            match = _OLD_NAME_RE.match(line)
            if match and match.group("name"):
                current.old_path = match.group("name")
            continue

        # -- Hunks --------------------------------------------------------
        hunk_match = _HUNK_RE.match(line)
        if hunk_match:
            old_start = int(hunk_match.group(1))
            old_count = int(hunk_match.group(2) or 1)
            new_start = int(hunk_match.group(3))
            new_count = int(hunk_match.group(4) or 1)
            current_hunk = Hunk(
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
            )
            current.hunks.append(current_hunk)
            continue

        # -- Content lines -------------------------------------------------
        if current_hunk is None:
            continue

        if line.startswith(("+", "-", " ")):
            current_hunk.new_lines.append(line)
            current_hunk.old_lines.append(line)

    return files


def find_issue_line(issue_line: int, content: str) -> int | None:
    """Return the line number of the first non-blank line in ``content``.

    Helper used when a static-analysis tool only reports a starting line but
    we want a stable anchor for comments. Returns the same value when it is
    already valid.
    """
    if issue_line and issue_line > 0:
        return issue_line
    for idx, line in enumerate(content.splitlines()):
        if line.strip():
            return idx + 1
    return None


def is_python_file(path: str) -> bool:
    """Return True when the given path looks like a Python source file."""
    return PurePosixPath(path).suffix in {".py", ".pyi"} or PurePosixPath(
        path
    ).name in {"pyproject.toml", "setup.py", "conftest.py"}