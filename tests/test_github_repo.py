"""Tests for downloading and safely extracting GitHub repos (no network)."""

from __future__ import annotations

import io
import tarfile
import urllib.error
from pathlib import Path
from typing import Any

import pytest

import github_repo
from github_repo import RepoError, RepoRef, extract_safely, fetch_repo, parse_repo

SHA = "c184a0aa7339f34552864ca8adcd1b9b5191e9ea"


# --- parse_repo -------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "psf/requests",
        " psf/requests ",
        "https://github.com/psf/requests",
        "https://github.com/psf/requests/",
        "https://github.com/psf/requests.git",
        "github.com/psf/requests",
        "http://www.github.com/psf/requests",
        "https://github.com/psf/requests/tree/main/src/requests",
        "https://github.com/psf/requests/blob/main/README.md#L10",
        "https://github.com/psf/requests?tab=readme",
    ],
)
def test_parse_repo_accepts(text: str) -> None:
    assert parse_repo(text) == RepoRef("psf", "requests")


@pytest.mark.parametrize(
    "text",
    ["", "requests", "https://gitlab.com/psf/requests", "psf/requests/extra", "-bad/repo",
     "owner/..", "https://github.com/psf", "psf/re po", "a" * 40 + "/repo"],
)
def test_parse_repo_rejects(text: str) -> None:
    with pytest.raises(RepoError):
        parse_repo(text)


# --- extract_safely ---------------------------------------------------------

def make_tar(entries: list[tuple[str, Any]], pax_comment: str | None = None) -> bytes:
    """entries: (name, bytes) for files, (name, ('symlink', target)) for links, (name, None) for dirs."""
    buf = io.BytesIO()
    pax = {"comment": pax_comment} if pax_comment else None
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT, pax_headers=pax) as tar:
        for name, content in entries:
            info = tarfile.TarInfo(name)
            if content is None:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            elif isinstance(content, tuple):
                info.type = tarfile.SYMTYPE if content[0] == "symlink" else tarfile.LNKTYPE
                info.linkname = content[1]
                tar.addfile(info)
            else:
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def extract(tmp_path: Path, entries: list[tuple[str, Any]]) -> tuple[int, Path]:
    data = make_tar(entries)
    dest = tmp_path / "out"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        return extract_safely(tar, dest), dest


def test_extract_strips_top_dir(tmp_path: Path) -> None:
    files, dest = extract(tmp_path, [
        ("repo-abc/", None),
        ("repo-abc/README.md", b"hello"),
        ("repo-abc/src/app.py", b"x = 1\n"),
    ])
    assert files == 2
    assert (dest / "README.md").read_bytes() == b"hello"
    assert (dest / "src" / "app.py").read_text() == "x = 1\n"


def test_extract_skips_links(tmp_path: Path) -> None:
    files, dest = extract(tmp_path, [
        ("repo-abc/real.txt", b"ok"),
        ("repo-abc/link", ("symlink", "/etc/passwd")),
        ("repo-abc/hard", ("hardlink", "repo-abc/real.txt")),
    ])
    assert files == 1
    assert not (dest / "link").exists() and not (dest / "hard").exists()


@pytest.mark.parametrize(
    "evil", ["repo-abc/../../escape.txt", "/abs/escape.txt", "repo-abc/../escape.txt", "escape.txt"]
)
def test_extract_blocks_path_traversal(tmp_path: Path, evil: str) -> None:
    files, dest = extract(tmp_path, [(evil, b"pwned"), ("repo-abc/ok.txt", b"ok")])
    assert files == 1
    assert not any(p.name == "escape.txt" for p in tmp_path.rglob("*"))


def test_extract_file_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(github_repo, "REPO_MAX_FILES", 2)
    with pytest.raises(RepoError, match="more than 2 files"):
        extract(tmp_path, [(f"repo-abc/f{i}.txt", b"x") for i in range(3)])


def test_extract_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(github_repo, "REPO_MAX_EXTRACTED_BYTES", 10)
    with pytest.raises(RepoError, match="too large"):
        extract(tmp_path, [("repo-abc/big.txt", b"x" * 11)])


# --- fetch_repo (fake GitHub) -----------------------------------------------

class FakeResponse:
    def __init__(self, data: bytes, url: str) -> None:
        self._buf = io.BytesIO(data)
        self._url = url

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc: object) -> None:
        pass


class FakeGitHub:
    def __init__(self, data: bytes, final_url: str = f"https://codeload.github.com/psf/requests/tar.gz/{SHA}") -> None:
        self.data, self.final_url, self.calls = data, final_url, 0

    def __call__(self, request: Any, timeout: float) -> FakeResponse:
        self.calls += 1
        assert request.full_url == "https://github.com/psf/requests/archive/HEAD.tar.gz"
        assert "repo-helper" in request.headers["User-agent"]
        return FakeResponse(self.data, self.final_url)


REF = RepoRef("psf", "requests")
TARBALL = make_tar([("requests-x/src/api.py", b"def get(): pass\n"), ("requests-x/README.md", b"# hi")])


def test_fetch_downloads_and_pins_commit(tmp_path: Path) -> None:
    gh = FakeGitHub(TARBALL)
    repo = fetch_repo(REF, cache_dir=tmp_path, opener=gh)
    assert repo.sha == SHA and repo.files == 2
    assert (repo.path / "src" / "api.py").read_text() == "def get(): pass\n"


def test_fetch_uses_cache(tmp_path: Path) -> None:
    gh = FakeGitHub(TARBALL)
    first = fetch_repo(REF, cache_dir=tmp_path, opener=gh)
    second = fetch_repo(REF, cache_dir=tmp_path, opener=gh)
    assert gh.calls == 1 and first.path == second.path


def test_fetch_cache_expires(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gh = FakeGitHub(TARBALL)
    fetch_repo(REF, cache_dir=tmp_path, opener=gh)
    monkeypatch.setattr(github_repo, "REPO_CACHE_TTL_SECONDS", -1)
    fetch_repo(REF, cache_dir=tmp_path, opener=gh)
    assert gh.calls == 2


def test_fetch_sha_from_pax_header_when_url_has_none(tmp_path: Path) -> None:
    data = make_tar([("r-x/a.txt", b"a")], pax_comment=SHA)
    repo = fetch_repo(REF, cache_dir=tmp_path, opener=FakeGitHub(data, final_url="https://example.com/no-sha"))
    assert repo.sha == SHA


def test_fetch_not_found(tmp_path: Path) -> None:
    def missing(request: Any, timeout: float) -> Any:
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)  # type: ignore[arg-type]

    with pytest.raises(RepoError, match="Couldn't find psf/requests"):
        fetch_repo(REF, cache_dir=tmp_path, opener=missing)


def test_fetch_download_too_large(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(github_repo, "REPO_MAX_DOWNLOAD_BYTES", 10)
    with pytest.raises(RepoError, match="too large"):
        fetch_repo(REF, cache_dir=tmp_path, opener=FakeGitHub(TARBALL))
    assert not any(p.is_dir() for p in tmp_path.iterdir())  # nothing half-extracted left behind


def test_cache_eviction_keeps_newest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(github_repo, "REPO_CACHE_MAX_REPOS", 1)
    first = fetch_repo(RepoRef("psf", "requests"), cache_dir=tmp_path, opener=FakeGitHub(TARBALL))

    class OtherRepo(FakeGitHub):
        def __call__(self, request: Any, timeout: float) -> FakeResponse:
            self.calls += 1
            return FakeResponse(self.data, f"https://codeload.github.com/a/b/tar.gz/{'f' * 40}")

    second = fetch_repo(RepoRef("a", "b"), cache_dir=tmp_path, opener=OtherRepo(TARBALL))
    assert second.path.is_dir() and not first.path.exists()
