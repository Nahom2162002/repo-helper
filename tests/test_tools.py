from __future__ import annotations

from pathlib import Path

import pytest

import tools
from tools import ToolError, list_files, read_file, run_tool, search_code


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def hello():\n    return 'Hello World'\n")
    (tmp_path / "README.md").write_text("# Demo\nhello docs\n")
    (tmp_path / "image.bin").write_bytes(b"\x89PNG\x00\x00binary hello")
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=sk-hello-secret\n")
    (tmp_path / ".env.example").write_text("ANTHROPIC_API_KEY=\n")
    for skipped in (".git", ".venv", "node_modules"):
        (tmp_path / skipped).mkdir()
        (tmp_path / skipped / "hidden.py").write_text("hello = 1\n")
    return tmp_path


# --- list_files -------------------------------------------------------------

def test_list_files_root(repo: Path) -> None:
    out = list_files(repo, ".").splitlines()
    assert "src/app.py" in out
    assert "README.md" in out


def test_list_files_skips_ignored_dirs(repo: Path) -> None:
    out = list_files(repo, ".")
    assert ".git" not in out and ".venv" not in out and "node_modules" not in out


def test_list_files_subdir(repo: Path) -> None:
    assert list_files(repo, "src") == "src/app.py"


def test_list_files_blocks_escape(repo: Path) -> None:
    assert list_files(repo, "..").startswith("Error")


def test_list_files_caps_entries(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "MAX_LIST_ENTRIES", 1)
    assert "truncated" in list_files(repo, ".")


# --- read_file --------------------------------------------------------------

def test_read_file(repo: Path) -> None:
    out = read_file(repo, "src/app.py")
    assert out.splitlines()[0] == "[src/app.py: lines 1-2 of 2]"
    assert "    1  def hello():" in out
    assert not isinstance(out, ToolError)


def test_read_file_line_range(repo: Path) -> None:
    (repo / "long.py").write_text("".join(f"x{i} = {i}\n" for i in range(1, 101)))
    out = read_file(repo, "long.py", start_line=40, end_line=42).splitlines()
    assert out == ["[long.py: lines 40-42 of 100]", "   40  x40 = 40", "   41  x41 = 41", "   42  x42 = 42"]


def test_read_file_end_line_past_eof_is_clamped(repo: Path) -> None:
    assert read_file(repo, "src/app.py", start_line=2, end_line=999).startswith("[src/app.py: lines 2-2 of 2]")


@pytest.mark.parametrize(
    ("start", "end", "msg"),
    [(0, None, "1 or greater"), (99, None, "past the end"), (2, 1, "greater than or equal")],
)
def test_read_file_bad_range(repo: Path, start: int, end: int | None, msg: str) -> None:
    out = read_file(repo, "src/app.py", start_line=start, end_line=end)
    assert isinstance(out, ToolError) and msg in out


def test_read_file_truncation_says_how_to_continue(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (repo / "long.py").write_text("".join(f"x{i} = {i}\n" for i in range(1, 101)))
    monkeypatch.setattr(tools, "MAX_FILE_CHARS", 100)
    out = read_file(repo, "long.py")
    header = out.splitlines()[0]
    assert header.startswith("[long.py: lines 1-") and header.endswith(" of 100]")
    last_shown = int(header.split("-")[1].split(" ")[0])
    assert f"start_line={last_shown + 1}" in out.splitlines()[-1]
    # Following the instruction reaches the rest of the file.
    assert read_file(repo, "long.py", start_line=last_shown + 1).startswith(f"[long.py: lines {last_shown + 1}-")


def test_read_file_content_starting_with_error_is_not_an_error(repo: Path) -> None:
    (repo / "errors.txt").write_text("Error: this is just file content\n")
    out = read_file(repo, "errors.txt")
    assert not isinstance(out, ToolError)
    assert "Error: this is just file content" in out


def test_read_file_empty(repo: Path) -> None:
    (repo / "empty.py").write_text("")
    assert read_file(repo, "empty.py") == "[empty.py: empty file]"


@pytest.mark.parametrize("bad", ["../outside.txt", "../../etc/passwd", "src/../../x"])
def test_read_file_blocks_escape(repo: Path, bad: str) -> None:
    assert "outside the repository" in read_file(repo, bad)


def test_read_file_blocks_absolute_path(repo: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    other = tmp_path_factory.mktemp("other") / "secret.txt"
    other.write_text("secret")
    assert "outside the repository" in read_file(repo, str(other))


def test_read_file_missing(repo: Path) -> None:
    assert read_file(repo, "nope.py").startswith("Error")


def test_read_file_binary(repo: Path) -> None:
    assert "binary" in read_file(repo, "image.bin")


def test_read_file_skipped_dir(repo: Path) -> None:
    assert read_file(repo, ".git/hidden.py").startswith("Error")


# --- search_code ------------------------------------------------------------

def test_search_code_finds_matches_case_insensitive(repo: Path) -> None:
    out = search_code(repo, "HELLO")
    assert "src/app.py:1:" in out
    assert "README.md:2:" in out


def test_search_code_skips_binary_and_ignored(repo: Path) -> None:
    out = search_code(repo, "hello")
    assert "image.bin" not in out
    assert "hidden.py" not in out


def test_search_code_no_matches(repo: Path) -> None:
    assert search_code(repo, "zzz_not_here").startswith("No matches")


def test_search_code_empty_query(repo: Path) -> None:
    assert search_code(repo, "  ").startswith("Error")


def test_search_code_caps_matches(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "MAX_SEARCH_MATCHES", 1)
    out = search_code(repo, "hello").splitlines()
    assert len(out) == 2 and "stopped" in out[1]


# --- secret files -----------------------------------------------------------

def test_secret_file_not_listed(repo: Path) -> None:
    out = list_files(repo, ".").splitlines()
    assert ".env" not in out
    assert ".env.example" in out  # templates stay visible


def test_secret_file_not_readable(repo: Path) -> None:
    assert "secrets" in read_file(repo, ".env")


def test_secret_file_not_searched(repo: Path) -> None:
    assert "sk-hello-secret" not in search_code(repo, "hello")


@pytest.mark.parametrize(
    "name",
    [".env", ".env.local", "server.pem", "id_rsa", "client_secret.json", "secrets.yaml",
     "app-secrets.TOML", "Secret.txt"],
)
def test_is_secret_file(name: str) -> None:
    assert tools.is_secret_file(name)


@pytest.mark.parametrize(
    "name",
    ["app.py", ".env.example", "environment.py", "secrets_manager.py", "secret_santa.js", "test_secrets.py"],
)
def test_is_not_secret_file(name: str) -> None:
    assert not tools.is_secret_file(name)


# --- run_tool ---------------------------------------------------------------

def test_run_tool_unknown(repo: Path) -> None:
    out = run_tool(repo, "rm_rf", {})
    assert isinstance(out, ToolError) and out.startswith("Error: unknown tool")


def test_run_tool_bad_args(repo: Path) -> None:
    out = run_tool(repo, "read_file", {"wrong": "x"})
    assert isinstance(out, ToolError) and out.startswith("Error: bad arguments")


def test_run_tool_non_numeric_line(repo: Path) -> None:
    out = run_tool(repo, "read_file", {"path": "src/app.py", "start_line": "ten"})
    assert isinstance(out, ToolError) and "bad arguments" in out


@pytest.mark.parametrize(
    ("name", "args"),
    [("list_files", {"subdir": ".."}), ("read_file", {"path": "nope.py"}), ("search_code", {"query": ""})],
)
def test_every_tool_failure_is_a_tool_error(repo: Path, name: str, args: dict[str, str]) -> None:
    assert isinstance(run_tool(repo, name, args), ToolError)


def test_run_tool_dispatches(repo: Path) -> None:
    assert "def hello" in run_tool(repo, "read_file", {"path": "src/app.py"})
