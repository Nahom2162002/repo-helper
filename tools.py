"""Read-only tools the agent can call to explore a repository.

Every tool:
- takes the repo root as its first argument,
- refuses paths that escape the root,
- returns a string (errors included) instead of raising, so the model can
  read the error and try something else. Errors are returned as ToolError, a
  str subclass, so callers can tell a failure apart from file content that
  merely starts with the word "Error".
"""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from typing import Any, Callable, Iterator

from config import (
    MAX_FILE_CHARS,
    MAX_LIST_ENTRIES,
    MAX_SEARCH_FILE_BYTES,
    MAX_SEARCH_MATCHES,
    SECRET_FILE_ALLOW,
    SECRET_FILE_PATTERNS,
    SKIP_DIRS,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class ToolError(str):
    """A tool result that is an error message. Behaves exactly like a str."""


def error(message: str) -> ToolError:
    return ToolError(f"Error: {message}")


def resolve_in_repo(root: Path, rel_path: str) -> Path | None:
    """Resolve rel_path against root; return None if it escapes the root."""
    root = root.resolve()
    candidate = (root / rel_path).resolve()
    if candidate == root or candidate.is_relative_to(root):
        return candidate
    return None


def is_binary(path: Path) -> bool:
    """Heuristic: a file containing a NUL byte in its first 8 KB is binary."""
    try:
        with path.open("rb") as f:
            return b"\x00" in f.read(8192)
    except OSError:
        return True


def is_secret_file(name: str) -> bool:
    """True for files like .env or *.pem that may contain credentials."""
    lower = name.lower()
    if lower in SECRET_FILE_ALLOW:
        return False
    return any(fnmatch.fnmatch(lower, pat) for pat in SECRET_FILE_PATTERNS)


def iter_repo_files(start: Path) -> Iterator[Path]:
    """Yield every non-skipped, non-secret file under start, in sorted order."""
    for dirpath, dirnames, filenames in os.walk(start):
        # Prune skipped dirs in place so os.walk never descends into them.
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            if not is_secret_file(name):
                yield Path(dirpath) / name


def rel(root: Path, path: Path) -> str:
    """Repo-relative path with forward slashes (stable across OSes)."""
    return path.relative_to(root.resolve()).as_posix()


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def list_files(root: Path, subdir: str = ".") -> str:
    """List files (recursively) under subdir, relative to the repo root."""
    target = resolve_in_repo(root, subdir)
    if target is None:
        return error(f"path '{subdir}' is outside the repository.")
    if not target.is_dir():
        return error(f"'{subdir}' is not a directory.")

    lines: list[str] = []
    for path in iter_repo_files(target):
        if len(lines) >= MAX_LIST_ENTRIES:
            lines.append(f"... (truncated at {MAX_LIST_ENTRIES} entries; list a subdirectory)")
            break
        lines.append(rel(root, path))
    return "\n".join(lines) if lines else "(no files)"


def read_file(root: Path, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
    """Return numbered lines from a file, optionally a line range.

    Output starts with a header '[path: lines A-B of N]' and is capped at about
    MAX_FILE_CHARS; when capped, a footer says which start_line to request next.
    """
    target = _readable_file(root, path)
    if isinstance(target, ToolError):
        return target
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        return error(f"could not read '{path}': {e}")

    name = rel(root, target)
    total = len(lines)
    if total == 0:
        return f"[{name}: empty file]"

    start = 1 if start_line is None else int(start_line)
    end = total if end_line is None else min(int(end_line), total)
    if start < 1:
        return error("start_line must be 1 or greater.")
    if start > total:
        return error(f"start_line {start} is past the end of '{name}' ({total} lines).")
    if end < start:
        return error("end_line must be greater than or equal to start_line.")

    shown, last = _numbered_lines(lines, start, end)
    out = f"[{name}: lines {start}-{last} of {total}]\n" + "\n".join(shown)
    if last < end:
        out += (
            f"\n[truncated at ~{MAX_FILE_CHARS} characters. "
            f"Call read_file with start_line={last + 1} to continue.]"
        )
    return out


def _readable_file(root: Path, path: str) -> Path | ToolError:
    """Resolve path and apply every safety check; return the Path or an error."""
    target = resolve_in_repo(root, path)
    if target is None:
        return error(f"path '{path}' is outside the repository.")
    if not target.is_file():
        return error(f"file '{path}' not found.")
    if any(part in SKIP_DIRS for part in target.relative_to(root.resolve()).parts):
        return error(f"'{path}' is in a skipped directory.")
    if is_secret_file(target.name):
        return error(f"'{path}' may contain secrets and cannot be read.")
    if is_binary(target):
        return error(f"'{path}' looks like a binary file.")
    return target


def _numbered_lines(lines: list[str], start: int, end: int) -> tuple[list[str], int]:
    """Format lines start..end as '  NNN  text' until the character budget runs out.

    Returns the formatted lines and the number of the last line included.
    """
    shown: list[str] = []
    used = 0
    last = start - 1
    for n in range(start, end + 1):
        line = f"{n:>5}  {lines[n - 1]}"
        if shown and used + len(line) + 1 > MAX_FILE_CHARS:
            break
        shown.append(line[:MAX_FILE_CHARS])  # a single huge line (minified JS) still fits
        used += len(line) + 1
        last = n
    return shown, last


def search_code(root: Path, query: str) -> str:
    """Case-insensitive substring search. Returns 'path:line: text' matches."""
    if not query.strip():
        return error("query must not be empty.")

    needle = query.lower()
    matches: list[str] = []
    for path in iter_repo_files(root.resolve()):
        if _skip_for_search(root, path):
            continue
        for lineno, line in _read_lines(path):
            if needle in line.lower():
                matches.append(f"{rel(root, path)}:{lineno}: {line.strip()[:200]}")
                if len(matches) >= MAX_SEARCH_MATCHES:
                    matches.append(f"... (stopped at {MAX_SEARCH_MATCHES} matches; refine the query)")
                    return "\n".join(matches)
    return "\n".join(matches) if matches else f"No matches for '{query}'."


def _skip_for_search(root: Path, path: Path) -> bool:
    if resolve_in_repo(root, str(path)) is None:  # symlink pointing outside the repo
        return True
    try:
        return path.stat().st_size > MAX_SEARCH_FILE_BYTES or is_binary(path)
    except OSError:
        return True


def _read_lines(path: Path) -> Iterator[tuple[int, str]]:
    try:
        with path.open(encoding="utf-8", errors="replace") as f:
            yield from enumerate(f, start=1)
    except OSError:
        return


# ---------------------------------------------------------------------------
# Schemas + dispatch (what the model sees, and how we route its calls)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "list_files",
        "description": (
            "Recursively list files in the repository, or in a subdirectory of it. "
            "Paths are relative to the repo root. Use this first to get oriented."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "subdir": {
                    "type": "string",
                    "description": "Subdirectory relative to the repo root. Use '.' for the root.",
                }
            },
            "required": ["subdir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_file",
        "description": (
            "Read a text file from the repository. Lines are numbered, and the first line of the "
            "output says which lines are shown, e.g. '[app.py: lines 1-400 of 900]'. Output is "
            f"capped at about {MAX_FILE_CHARS} characters; for long files, pass start_line/end_line "
            "to read the part you need (search results give you line numbers to aim for)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the repo root."},
                "start_line": {"type": "integer", "description": "First line to show (1-based). Default 1."},
                "end_line": {"type": "integer", "description": "Last line to show (inclusive). Default: end of file."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_code",
        "description": (
            "Case-insensitive literal substring search across all text files. Returns up to "
            f"{MAX_SEARCH_MATCHES} matches as 'path:line: text'. Good for finding where a "
            "function, class, or string is defined or used."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Text to search for."}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]

SEMANTIC_SEARCH_SCHEMA: dict[str, Any] = {
    "name": "semantic_search",
    "description": (
        "Search the repository by meaning, using a vector index of code chunks. Use it for "
        "conceptual questions where you don't know the exact identifier (e.g. 'where are "
        "users authenticated?'). Returns file paths, line ranges and snippets; use read_file "
        "to see full context. Use search_code instead when you know an exact name or string."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Natural-language description of the code you want."},
            "k": {"type": "integer", "description": "Number of results (1-20, default 5)."},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

# Stage 1 tools only (no index needed) vs. all tools including RAG.
BASE_TOOL_SCHEMAS: list[dict[str, Any]] = TOOL_SCHEMAS
ALL_TOOL_SCHEMAS: list[dict[str, Any]] = [*TOOL_SCHEMAS, SEMANTIC_SEARCH_SCHEMA]


def _semantic_search(root: Path, query: str, k: int = 5) -> str:
    # Lazy import: keeps chromadb/LangChain out of the import path unless the tool is used,
    # and avoids a circular import (indexer imports helpers from this module).
    from indexer import semantic_search

    return semantic_search(root, query, k)


_DISPATCH: dict[str, Callable[..., str]] = {
    "list_files": list_files,
    "read_file": read_file,
    "search_code": search_code,
    "semantic_search": _semantic_search,
}


def run_tool(root: Path, name: str, args: dict[str, Any]) -> str:
    """Run a tool by name. Never raises: unknown tools and bad args become error strings."""
    func = _DISPATCH.get(name)
    if func is None:
        return error(f"unknown tool '{name}'.")
    try:
        return func(root, **args)
    except (TypeError, ValueError) as e:  # wrong/missing/mistyped arguments from the model
        return error(f"bad arguments for {name}: {e}")
    except Exception as e:  # last-resort guard so one bad call can't crash the loop
        return error(f"{name} failed: {type(e).__name__}: {e}")
