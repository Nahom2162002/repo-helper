"""Stage 4: expose repo-helper's tools over MCP (Model Context Protocol).

Any MCP client (Claude Desktop, Claude Code, ...) can launch this server and call
list_files, read_file, search_code and semantic_search on one repository. The
client's own model does the reasoning, so no Anthropic API key is needed here.

    python mcp_server.py --repo <path>          # stdio transport (what clients launch)
    REPO_HELPER_REPO=<path> python mcp_server.py

Never print to stdout in this process: with the stdio transport, stdout *is* the
protocol channel. Log to stderr.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError
from mcp.types import ToolAnnotations

import tools
from config import DEFAULT_K

INSTRUCTIONS = """Read-only tools for exploring one local code repository.
Paths are relative to the repository root. Start with list_files or search_code,
then read_file to confirm. semantic_search finds code by meaning but needs the
repo to be indexed first (python main.py --repo <path> --index)."""

READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)


def checked(output: str) -> str:
    """Turn our ToolError strings into MCP errors, so the client sees isError=true."""
    if isinstance(output, tools.ToolError):
        raise MCPToolError(str(output))
    return output


def create_server(repo: Path) -> MCPServer:
    """Build an MCP server whose tools are bound to `repo`."""
    root = repo.resolve()
    server = MCPServer(name="repo-helper", instructions=INSTRUCTIONS + f"\nRepository: {root.name}")

    # Each tool is a thin wrapper around the same functions the CLI agent uses.
    # MCPServer builds the JSON schema from the type hints and the docstring.

    @server.tool(annotations=READ_ONLY)
    def list_files(subdir: str = ".") -> str:
        """Recursively list files in the repository or one of its subdirectories."""
        return checked(tools.list_files(root, subdir))

    @server.tool(annotations=READ_ONLY)
    def read_file(path: str, start_line: int | None = None, end_line: int | None = None) -> str:
        """Read a text file (path relative to the repo root) with numbered lines.

        The first output line says which lines are shown, e.g. '[app.py: lines 1-400 of 900]'.
        Output is capped at ~20k characters; pass start_line/end_line to read other parts.
        """
        return checked(tools.read_file(root, path, start_line, end_line))

    @server.tool(annotations=READ_ONLY)
    def search_code(query: str) -> str:
        """Case-insensitive literal substring search. Returns up to 50 'path:line: text' matches."""
        return checked(tools.search_code(root, query))

    @server.tool(annotations=READ_ONLY)
    def semantic_search(query: str, k: int = DEFAULT_K) -> str:
        """Search code by meaning. Returns file paths, line ranges and snippets for the k best chunks."""
        from indexer import semantic_search as search  # lazy: chromadb is slow to import

        return checked(search(root, query, k))

    return server


def resolve_repo(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description="repo-helper MCP server (stdio).")
    p.add_argument("--repo", type=Path, default=os.environ.get("REPO_HELPER_REPO"),
                   help="Repository root (or set REPO_HELPER_REPO).")
    args = p.parse_args(argv)
    if args.repo is None:
        p.error("pass --repo or set REPO_HELPER_REPO")
    repo = Path(args.repo).expanduser().resolve()
    if not repo.is_dir():
        p.error(f"{repo} is not a directory")
    return repo


def main(argv: list[str] | None = None) -> None:
    repo = resolve_repo(argv)
    print(f"repo-helper MCP server serving {repo}", file=sys.stderr)
    create_server(repo).run(transport="stdio")


if __name__ == "__main__":
    main()
