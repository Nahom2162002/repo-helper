"""Download public GitHub repos for the web app, safely and with size limits.

The web app can't run git, so it downloads GitHub's tarball of the default branch
(https://github.com/<owner>/<repo>/archive/HEAD.tar.gz). That URL redirects to a
codeload URL containing the commit SHA, which pins every citation link to the exact
code the agent read.

Repos are untrusted input, so extraction is strict:
- only regular files and directories are written (symlinks and hard links are skipped),
- every path is checked to stay inside the destination folder,
- download size, file count and total extracted size are capped.
"""

from __future__ import annotations

import json
import re
import shutil
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from config import (
    REPO_CACHE_DIR,
    REPO_CACHE_MAX_REPOS,
    REPO_CACHE_TTL_SECONDS,
    REPO_MAX_DOWNLOAD_BYTES,
    REPO_MAX_EXTRACTED_BYTES,
    REPO_MAX_FILES,
)

# owner/repo, a github.com URL, or a github.com URL with extra path (/tree/main/...).
_URL = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/(?P<owner>[^/\s]+)/(?P<name>[^/\s#?]+?)(?:\.git)?/?(?:[/#?].*)?$",
    re.IGNORECASE,
)
_SHORT = re.compile(r"^(?P<owner>[^/\s]+)/(?P<name>[^/\s]+?)(?:\.git)?$")
_OWNER = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_NAME = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_SHA_IN_URL = re.compile(r"/([0-9a-f]{40})(?:$|[/?#])")

USER_AGENT = "repo-helper (+https://github.com/Nahom2162002/repo-helper)"
_CHUNK = 1024 * 1024


class RepoError(Exception):
    """A problem with the requested repo, phrased for the person who asked."""


@dataclass(frozen=True)
class RepoRef:
    owner: str
    name: str

    @property
    def slug(self) -> str:
        return f"{self.owner}/{self.name}"


@dataclass(frozen=True)
class FetchedRepo:
    ref: RepoRef
    sha: str
    path: Path
    files: int


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_repo(text: str) -> RepoRef:
    """Accept 'owner/repo' or any github.com URL pointing into a repo."""
    text = (text or "").strip()
    m = _URL.match(text) or _SHORT.match(text)
    if not m:
        raise RepoError("Enter a public GitHub repo as owner/repo or a github.com URL.")
    owner, name = m["owner"], m["name"]
    if not _OWNER.match(owner) or not _NAME.match(name) or name in {".", ".."}:
        raise RepoError("That doesn't look like a valid GitHub owner/repo name.")
    return RepoRef(owner, name)


# ---------------------------------------------------------------------------
# Fetching (with an on-disk cache)
# ---------------------------------------------------------------------------

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def fetch_repo(
    ref: RepoRef,
    cache_dir: Path = REPO_CACHE_DIR,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> FetchedRepo:
    """Return a local copy of the repo's default branch, downloading it if needed."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"{ref.owner}__{ref.name}".lower()
    # One download per repo at a time; concurrent requests for it wait and reuse the result.
    with _lock_for(key):
        cached = _read_cache(cache_dir, key, ref)
        if cached is not None:
            return cached
        repo = _download_and_extract(ref, cache_dir, key, opener)
        _write_cache(cache_dir, key, repo)
        _evict(cache_dir)
        return repo


def _index_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / f"{key}.json"


def _read_cache(cache_dir: Path, key: str, ref: RepoRef) -> FetchedRepo | None:
    try:
        info = json.loads(_index_path(cache_dir, key).read_text())
    except (OSError, ValueError):
        return None
    path = Path(info["path"])
    if time.time() - info["fetched_at"] > REPO_CACHE_TTL_SECONDS or not path.is_dir():
        return None
    return FetchedRepo(ref, info["sha"], path, info["files"])


def _write_cache(cache_dir: Path, key: str, repo: FetchedRepo) -> None:
    _index_path(cache_dir, key).write_text(json.dumps(
        {"sha": repo.sha, "path": str(repo.path), "files": repo.files, "fetched_at": time.time()}
    ))


def _evict(cache_dir: Path) -> None:
    """Keep only the most recently fetched repos so /tmp doesn't fill up."""
    entries: list[tuple[float, Path, str]] = []
    for index in cache_dir.glob("*.json"):
        try:
            info = json.loads(index.read_text())
            entries.append((info["fetched_at"], index, str(info["path"])))
        except (OSError, ValueError, KeyError):
            index.unlink(missing_ok=True)
    entries.sort(reverse=True)
    keep = {path for _, _, path in entries[:REPO_CACHE_MAX_REPOS]}
    for _, index, _ in entries[REPO_CACHE_MAX_REPOS:]:
        index.unlink(missing_ok=True)
    for child in cache_dir.iterdir():
        if child.is_dir() and str(child) not in keep:
            shutil.rmtree(child, ignore_errors=True)


def _download_and_extract(
    ref: RepoRef, cache_dir: Path, key: str, opener: Callable[..., Any]
) -> FetchedRepo:
    url = f"https://github.com/{ref.owner}/{ref.name}/archive/HEAD.tar.gz"
    with tempfile.TemporaryFile(dir=cache_dir) as archive:
        final_url = _download(url, archive, opener, ref)
        archive.seek(0)
        try:
            with tarfile.open(fileobj=archive, mode="r:gz") as tar:
                sha = _commit_sha(final_url, tar)
                staging = cache_dir / f".staging-{uuid.uuid4().hex}"
                try:
                    files = extract_safely(tar, staging)
                    dest = cache_dir / f"{key}__{sha[:12]}"
                    if dest.exists():  # same commit already extracted by an earlier request
                        shutil.rmtree(staging, ignore_errors=True)
                    else:
                        staging.replace(dest)
                except BaseException:
                    shutil.rmtree(staging, ignore_errors=True)
                    raise
        except tarfile.TarError as e:
            raise RepoError("GitHub returned an archive that couldn't be read.") from e
    return FetchedRepo(ref, sha, dest, files)


def _download(url: str, out: Any, opener: Callable[..., Any], ref: RepoRef) -> str:
    """Stream the tarball into `out`, enforcing the size cap. Returns the final URL."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with opener(request, timeout=30) as resp:
            total = 0
            while chunk := resp.read(_CHUNK):
                total += len(chunk)
                if total > REPO_MAX_DOWNLOAD_BYTES:
                    raise RepoError(
                        f"{ref.slug} is too large for the web demo "
                        f"(over {REPO_MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB compressed)."
                    )
                out.write(chunk)
            return resp.geturl()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise RepoError(f"Couldn't find {ref.slug}. Check the name, and that the repo is public.") from e
        raise RepoError(f"GitHub returned an error ({e.code}) for {ref.slug}. Try again shortly.") from e
    except urllib.error.URLError as e:
        raise RepoError("Couldn't reach GitHub. Try again shortly.") from e
    except TimeoutError as e:
        raise RepoError("Downloading the repo from GitHub timed out.") from e


def _commit_sha(final_url: str, tar: tarfile.TarFile) -> str:
    """The commit SHA, from the redirect URL or the archive's pax header (git archive writes it)."""
    m = _SHA_IN_URL.search(final_url)
    if m:
        return m[1]
    comment = (tar.pax_headers or {}).get("comment", "")
    if re.fullmatch(r"[0-9a-f]{40}", comment):
        return comment
    raise RepoError("Couldn't determine which commit GitHub sent.")


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_safely(tar: tarfile.TarFile, dest: Path) -> int:
    """Extract regular files from a GitHub tarball into dest, dropping its top-level folder.

    Returns the number of files written. Raises RepoError if a limit is exceeded.
    """
    dest.mkdir(parents=True)
    root = dest.resolve()
    files = 0
    total_bytes = 0
    for member in tar:
        if not member.isfile():
            continue  # directories are created as needed; links and devices are never written
        rel = _strip_top_dir(member.name)
        if rel is None:
            continue
        target = (root / rel).resolve()
        if not target.is_relative_to(root):
            continue  # path traversal attempt: skip it
        files += 1
        total_bytes += member.size
        if files > REPO_MAX_FILES:
            raise RepoError(f"This repo has more than {REPO_MAX_FILES:,} files, too many for the web demo.")
        if total_bytes > REPO_MAX_EXTRACTED_BYTES:
            raise RepoError(
                f"This repo is larger than {REPO_MAX_EXTRACTED_BYTES // (1024 * 1024)} MB "
                "uncompressed, too large for the web demo."
            )
        source = tar.extractfile(member)
        if source is None:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with source, target.open("wb") as out:
            shutil.copyfileobj(source, out)
    return files


def _strip_top_dir(name: str) -> PurePosixPath | None:
    """'requests-<sha>/src/x.py' -> 'src/x.py'. None for unsafe or top-level-only names."""
    parts = PurePosixPath(name).parts
    if len(parts) < 2 or name.startswith("/") or ".." in parts or ":" in parts[0]:
        return None
    return PurePosixPath(*parts[1:])
