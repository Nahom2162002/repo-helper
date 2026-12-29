"""Stage 2: index a repo into ChromaDB, and search it semantically.

Indexing:  walk repo -> split each file into chunks (LangChain splitters)
           -> embed with Chroma's default local model -> store in a persistent
           collection named after the repo.
Searching: embed the query with the same model -> nearest chunks -> return
           path, line range and a snippet for each.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_K,
    MAX_K,
    MAX_SEARCH_FILE_BYTES,
    MAX_SNIPPET_CHARS,
)
from tools import error, is_binary, iter_repo_files, rel

if TYPE_CHECKING:
    from chromadb.api import ClientAPI
    from chromadb.api.models.Collection import Collection

# File extension -> language-aware splitter. Anything else uses the generic splitter.
EXT_TO_LANGUAGE: dict[str, Language] = {
    ".py": Language.PYTHON, ".js": Language.JS, ".jsx": Language.JS, ".mjs": Language.JS,
    ".ts": Language.TS, ".tsx": Language.TS, ".java": Language.JAVA, ".kt": Language.KOTLIN,
    ".go": Language.GO, ".rs": Language.RUST, ".rb": Language.RUBY, ".php": Language.PHP,
    ".c": Language.C, ".h": Language.C, ".cpp": Language.CPP, ".hpp": Language.CPP,
    ".cs": Language.CSHARP, ".scala": Language.SCALA, ".swift": Language.SWIFT,
    ".md": Language.MARKDOWN, ".html": Language.HTML, ".lua": Language.LUA,
}

# Files that are text but add nothing but noise to the index.
SKIP_FILENAMES: frozenset[str] = frozenset(
    {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "Cargo.lock", "uv.lock"}
)

BATCH_SIZE = 500  # Chroma rejects very large single upserts


@dataclass
class Chunk:
    path: str
    start_line: int
    end_line: int
    text: str

    @property
    def id(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"


# ---------------------------------------------------------------------------
# Chroma plumbing
# ---------------------------------------------------------------------------

def collection_name(repo: Path) -> str:
    """Stable, Chroma-legal name per repo: readable prefix + hash of the absolute path."""
    resolved = repo.resolve()
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", resolved.name)[:40] or "repo"
    digest = hashlib.sha1(str(resolved).lower().encode()).hexdigest()[:10]
    return f"repo_{slug}_{digest}"


def get_client(persist_dir: Path = CHROMA_DIR) -> "ClientAPI":
    import chromadb  # imported lazily: it's slow to import and only needed here

    return chromadb.PersistentClient(path=str(persist_dir))


def get_collection(repo: Path, persist_dir: Path = CHROMA_DIR) -> "Collection | None":
    """Return the repo's collection, or None if the repo hasn't been indexed."""
    client = get_client(persist_dir)
    try:
        return client.get_collection(collection_name(repo))
    except Exception:  # Chroma raises different error types across versions
        return None


def is_indexed(repo: Path, persist_dir: Path = CHROMA_DIR) -> bool:
    if not persist_dir.exists():
        return False
    col = get_collection(repo, persist_dir)
    return col is not None and col.count() > 0


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def make_splitter(path: Path) -> RecursiveCharacterTextSplitter:
    kwargs: dict[str, Any] = {
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "add_start_index": True,  # lets us turn chunk offsets back into line numbers
    }
    language = EXT_TO_LANGUAGE.get(path.suffix.lower())
    if language is not None:
        return RecursiveCharacterTextSplitter.from_language(language, **kwargs)
    return RecursiveCharacterTextSplitter(**kwargs)


def chunk_file(root: Path, path: Path) -> list[Chunk]:
    """Split one file into chunks that remember their line range."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    if not text.strip():
        return []

    rel_path = rel(root, path)
    chunks: list[Chunk] = []
    for doc in make_splitter(path).create_documents([text]):
        start = doc.metadata.get("start_index", -1)
        if start < 0:  # splitter couldn't locate the chunk; skip rather than mislabel it
            continue
        start_line = text.count("\n", 0, start) + 1
        end_line = start_line + doc.page_content.count("\n")
        chunks.append(Chunk(rel_path, start_line, end_line, doc.page_content))
    return chunks


def should_index(path: Path) -> bool:
    if path.name in SKIP_FILENAMES:
        return False
    try:
        return path.stat().st_size <= MAX_SEARCH_FILE_BYTES and not is_binary(path)
    except OSError:
        return False


def collect_chunks(repo: Path) -> list[Chunk]:
    root = repo.resolve()
    chunks: list[Chunk] = []
    for path in iter_repo_files(root):
        if should_index(path):
            chunks.extend(chunk_file(root, path))
    return dedupe_ids(chunks)


def dedupe_ids(chunks: list[Chunk]) -> list[Chunk]:
    """Chroma ids must be unique; two tiny chunks can share a line range."""
    seen: set[str] = set()
    unique: list[Chunk] = []
    for c in chunks:
        if c.id not in seen:
            seen.add(c.id)
            unique.append(c)
    return unique


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def index_repo(repo: Path, persist_dir: Path = CHROMA_DIR) -> tuple[int, int]:
    """(Re)build the repo's collection. Returns (files_indexed, chunks_stored)."""
    chunks = collect_chunks(repo)
    client = get_client(persist_dir)
    name = collection_name(repo)

    # Full rebuild: simplest way to drop chunks from deleted or edited files.
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(
        name,
        metadata={"repo_path": str(repo.resolve()), "hnsw:space": "cosine"},
    )

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        col.add(
            ids=[c.id for c in batch],
            # Prefixing the path lets queries like "auth middleware" match on file names too.
            documents=[f"File: {c.path}\n{c.text}" for c in batch],
            metadatas=[
                {"path": c.path, "start_line": c.start_line, "end_line": c.end_line} for c in batch
            ],
        )
    return len({c.path for c in chunks}), len(chunks)


def semantic_search(root: Path, query: str, k: int = DEFAULT_K) -> str:
    """Tool entry point: top-k chunks by meaning. Returns a string, never raises."""
    if not query.strip():
        return error("query must not be empty.")
    k = max(1, min(int(k), MAX_K))

    col = get_collection(root, CHROMA_DIR) if CHROMA_DIR.exists() else None
    if col is None or col.count() == 0:
        return error("this repository has not been indexed. Run: python main.py --repo <path> --index")

    res = col.query(query_texts=[query], n_results=min(k, col.count()))
    return format_results(res["metadatas"][0], res["documents"][0], res["distances"][0])


def format_results(metadatas: list[Any], documents: list[str], distances: list[float]) -> str:
    blocks: list[str] = []
    for meta, doc, dist in zip(metadatas, documents, distances):
        snippet = doc.split("\n", 1)[1] if doc.startswith("File: ") else doc
        if len(snippet) > MAX_SNIPPET_CHARS:
            snippet = snippet[:MAX_SNIPPET_CHARS] + "\n..."
        header = f"{meta['path']}:{meta['start_line']}-{meta['end_line']}  (similarity {1 - dist:.2f})"
        blocks.append(f"{header}\n{snippet}")
    return "\n\n---\n\n".join(blocks) if blocks else "No results."
