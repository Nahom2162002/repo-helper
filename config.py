"""Central configuration constants for repo-helper."""

from pathlib import Path

# Model used by the agent. Override with the --model CLI flag.
MODEL: str = "claude-haiku-5-5"

# Per-response output cap. Non-streaming requests stay well under SDK timeouts at this size.
MAX_TOKENS: int = 16000

# Hard stop for the agent loop so a confused model can't call tools forever.
MAX_ITERATIONS: int = 15

# Tool output limits (keep tool results small so they don't flood the context window).
MAX_FILE_CHARS: int = 20_000
MAX_SEARCH_MATCHES: int = 50
MAX_LIST_ENTRIES: int = 500
MAX_SEARCH_FILE_BYTES: int = 1_000_000  # skip very large files when grepping

# --- RAG (Stage 2) ---
# Where ChromaDB persists its data (one collection per indexed repo).
CHROMA_DIR: Path = Path(__file__).resolve().parent / "chroma_data"
# Chroma's default embedding model (all-MiniLM-L6-v2) only reads ~256 tokens,
# so chunks are kept around 1000 characters.
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 150
DEFAULT_K: int = 5
MAX_K: int = 20
MAX_SNIPPET_CHARS: int = 600

# Files that may hold secrets: never listed, read, searched or indexed (fnmatch patterns,
# matched against the file name, case-insensitive). Keeps API keys out of prompts and the index.
SECRET_FILE_PATTERNS: tuple[str, ...] = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*",
    ".npmrc", ".pypirc", ".netrc", "credentials*.json",
    # "secret" only in data/config files: secrets.yaml, client_secret.json, ...
    # Source code such as secrets_manager.py stays readable.
    *(f"*secret*.{ext}" for ext in ("json", "yaml", "yml", "toml", "ini", "cfg", "conf", "env", "txt", "properties")),
)
# Template files that are safe to show despite matching a pattern above.
SECRET_FILE_ALLOW: tuple[str, ...] = (".env.example", ".env.sample", ".env.template")

# Directories never walked or read.
SKIP_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", "chroma_data"}
)
