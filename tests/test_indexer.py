"""Tests for chunking and the Chroma index (uses the local embedding model, no API key)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import indexer
from indexer import chunk_file, collection_name, index_repo, semantic_search


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "my repo!"  # awkward name on purpose: collection names must be sanitized
    root.mkdir()
    (root / "auth.py").write_text(
        "import hashlib\n\n\n"
        "def hash_password(password: str) -> str:\n"
        "    \"\"\"Hash a user's password before storing it.\"\"\"\n"
        "    return hashlib.sha256(password.encode()).hexdigest()\n"
    )
    (root / "shapes.py").write_text(
        "class Circle:\n    def area(self, r: float) -> float:\n        return 3.14159 * r * r\n"
    )
    (root / ".env").write_text("SECRET=should-not-be-indexed\n")
    (root / "package-lock.json").write_text('{"lockfileVersion": 3}\n')
    return root


@pytest.fixture
def chroma_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "chroma"
    monkeypatch.setattr(indexer, "CHROMA_DIR", path)
    return path


def test_collection_name_is_chroma_legal(repo: Path) -> None:
    name = collection_name(repo)
    assert re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{1,510}[a-zA-Z0-9]", name)
    assert collection_name(repo) == name  # stable


def test_collection_name_differs_per_repo(tmp_path: Path) -> None:
    assert collection_name(tmp_path / "a") != collection_name(tmp_path / "b")


def test_chunk_line_ranges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(indexer, "CHUNK_SIZE", 40)
    monkeypatch.setattr(indexer, "CHUNK_OVERLAP", 0)
    lines = [f"line_{i} = {i}" for i in range(1, 21)]
    f = tmp_path / "f.py"
    f.write_text("\n".join(lines) + "\n")

    chunks = chunk_file(tmp_path, f)
    assert len(chunks) > 1
    for c in chunks:
        # The text of each chunk must be exactly the lines its range claims.
        assert c.text == "\n".join(lines[c.start_line - 1 : c.end_line])


def test_index_and_search(repo: Path, chroma_dir: Path) -> None:
    files, chunks = index_repo(repo, chroma_dir)
    assert files == 2  # .env and the lock file are skipped
    assert chunks >= 2

    out = semantic_search(repo, "where are passwords hashed?", k=1)
    assert out.startswith("auth.py:1-")
    assert "should-not-be-indexed" not in semantic_search(repo, "SECRET", k=5)


def test_reindex_replaces_old_chunks(repo: Path, chroma_dir: Path) -> None:
    index_repo(repo, chroma_dir)
    (repo / "shapes.py").unlink()
    files, _ = index_repo(repo, chroma_dir)
    assert files == 1
    assert "shapes.py" not in semantic_search(repo, "circle area", k=5)


def test_search_unindexed_repo(repo: Path, chroma_dir: Path) -> None:
    assert "not been indexed" in semantic_search(repo, "anything")


def test_search_empty_query(repo: Path, chroma_dir: Path) -> None:
    assert semantic_search(repo, " ").startswith("Error")
