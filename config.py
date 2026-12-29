"""Central configuration constants for repo-helper."""

import tempfile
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

# --- Web app (app.py) ---
# Fewer iterations than the CLI: each public question is paid for by the site owner.
WEB_MAX_ITERATIONS: int = 12
MAX_QUESTION_CHARS: int = 500
# Limits on the GitHub repos visitors can ask about.
REPO_MAX_DOWNLOAD_BYTES: int = 50 * 1024 * 1024  # compressed tarball
REPO_MAX_FILES: int = 5_000
REPO_MAX_EXTRACTED_BYTES: int = 250 * 1024 * 1024
# Downloaded repos are cached in /tmp (500 MB on Vercel) and reused while the instance is warm.
REPO_CACHE_DIR: Path = Path(tempfile.gettempdir()) / "repo-helper-repos"
REPO_CACHE_TTL_SECONDS: int = 15 * 60  # re-download after this, to pick up new commits
REPO_CACHE_MAX_REPOS: int = 6
# Daily question quotas (both can be overridden with environment variables of the same name).
PER_IP_DAILY_LIMIT: int = 10
GLOBAL_DAILY_LIMIT: int = 300

# Directories never walked or read.
SKIP_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", "chroma_data"}
)
