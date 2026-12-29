# repo-helper

A command-line agent that answers questions about a local codebase. It uses the Anthropic Claude API with tool use, and the agent loop is written by hand, without an agent framework.

```
$ python main.py --repo ../some-project "Where is the database connection configured?"
Tool calls (repo: C:\...\some-project):
  -> search_code(query='database')  [1830 chars]
  -> read_file(path='app/db.py')  [2411 chars]

2 tool calls, 3 API calls

The connection is created in app/db.py:12 ...
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Credentials, either one:
- Run `ant auth login` (browser sign-in to the Claude Console).
- Put your key in `.env` as `ANTHROPIC_API_KEY=sk-ant-...` (copy `.env.example` if `.env` doesn't exist). `.env` is gitignored, and `main.py` loads it at startup. A key set in your shell overrides the one in `.env`.

## Usage

```bash
python main.py --repo <path> "your question"
python main.py --repo <path> --model claude-sonnet-5-5 "your question"
```

Tool calls are printed to stderr as they happen. The final answer goes to stdout.

### Semantic search (RAG)

```bash
python main.py --repo <path> --index              # build or rebuild the index
python main.py --repo <path> "your question"      # semantic_search is now available
python main.py --repo <path> --no-semantic "..."  # hide it (for comparisons)
```

`--index` splits every text file into chunks of about 1000 characters, using LangChain's language-aware splitters. It embeds them with Chroma's default local model (all-MiniLM-L6-v2, no API key needed) and stores them in `chroma_data/`, with one collection per repo. The first run downloads the model, about 80 MB. Re-run `--index` after the code changes: each run rebuilds the collection from scratch.

The `semantic_search(query, k)` tool returns `path:start-end (similarity)` followed by a snippet for each match. LangChain is used only for splitting. The agent loop is still the hand-written one in `agent.py`.

## Evaluation

```bash
python eval.py                         # 15 questions x {baseline, semantic}
python eval.py --repeats 2 --limit 5   # options: --config, --model, --workers
```

`evals/questions.json` holds 15 questions about [psf/requests](https://github.com/psf/requests) at tag `v2.32.3`. Each question lists the code that answers it: the file, the symbol, and its exact line range at that tag. A test checks that every range still starts at its symbol's definition. They are worded the way a newcomer would ask, without exact function names. On first run, `eval.py` clones the repo into `evals/sample_repo/` and builds its index. It then runs each question twice: once with the Stage 1 tools (`baseline`), and once with `semantic_search` added (`semantic`).

Metrics, from strictest to loosest:
- **Read answer accuracy** (the main metric): a `read_file` call actually showed lines overlapping the answer's line range. The eval knows which lines were shown from the `[path: lines A-B of N]` header that `read_file` prints.
- **Opened accuracy**: the agent opened an expected file, but possibly not the part with the answer.
- **Retrieval accuracy**: an expected file was opened, or showed up in a `search_code` or `semantic_search` result. `list_files` doesn't count, since it lists every path.
- **Averages**: tool calls, API calls, uncached input tokens, cache reads and writes, output tokens, estimated cost and seconds per question, plus the share of runs that used `semantic_search`.

Why the main metric works at line level: before `read_file` accepted line ranges, it showed only the first ~600 lines of a long file. The old file-level metric scored 100% while the agent couldn't see the answer to 2 of the 13 questions measured (`env-proxies`, `error-status`). Scored at line level, that run gets 85%.

Results are saved to `evals/results/<timestamp>.json`.

### Results

Run with `claude-haiku-5-5`, 15 questions × 2 configs × 2 repeats.

| | Before fixes¹ | After fixes: baseline | After fixes: semantic |
|---|---|---|---|
| Read answer accuracy | 85% | **100%** | **100%** |
| Avg tool calls | 10.2 / 9.4 | 7.9 | 7.4 |
| Avg API calls | 5.9 | 4.6 | 4.2 |
| Avg input tokens per question | ~81k / 89k, none cached | ~23k, 99.9% cached | ~22k, 99.9% cached |
| Avg cost per question | ~$0.009 | $0.0018 | $0.0018 |
| Avg seconds | 12.0 / 11.8 | 8.7 | 8.1 |
| Used `semantic_search` | – / 73% | – | 40% |

¹ Before `read_file` took line ranges and before prompt caching. That run covered 13 of the 15 questions (API credit ran out) and was rescored at line level afterwards. Where two values appear, they are baseline / semantic.

What the results show:
- **Line ranges fixed accuracy.** `env-proxies` and `error-status` went from failing every run to passing every run.
- **Cost per question fell about 80%.** Reading only the relevant lines cut the context to about a quarter. Prompt caching then bills nearly all of the remaining input at a tenth of the normal input price.
- **Semantic search makes no measurable difference on this repo.** Both configs reach 100% and differ by less than half a tool call. requests has about 18 well-named source files, so `search_code` followed by `read_file` at the matching line is enough. Measuring what RAG adds needs a larger repo with less obvious file names.

## MCP server

`mcp_server.py` makes the same four tools available to any MCP client, such as Claude Code or Claude Desktop, so that client's own model can explore your repo. The server never calls the Claude API, so it needs no API key. It uses the stdio transport: the client starts it as a subprocess and they talk over stdin/stdout.

```bash
python mcp_server.py --repo <path>     # or set REPO_HELPER_REPO=<path>
```

To use `semantic_search`, build the index first with `python main.py --repo <path> --index`. Use absolute paths below, and point at the venv's Python so the dependencies are found.

### Claude Code

```bash
claude mcp add repo-helper -- "C:/path/to/repo-helper/.venv/Scripts/python.exe" "C:/path/to/repo-helper/mcp_server.py" --repo "C:/path/to/your-project"
```

Check it with `claude mcp list` or `/mcp` inside Claude Code. Add `--scope project` to save the config to a `.mcp.json` file in the current project, which you can share with your team. macOS/Linux: the venv's Python is `.venv/bin/python`.

### Claude Desktop

Open Settings → Developer → Edit Config. The config file is `%APPDATA%\Claude\claude_desktop_config.json` on Windows and `~/Library/Application Support/Claude/claude_desktop_config.json` on macOS. Add:

```json
{
  "mcpServers": {
    "repo-helper": {
      "command": "C:/path/to/repo-helper/.venv/Scripts/python.exe",
      "args": ["C:/path/to/repo-helper/mcp_server.py", "--repo", "C:/path/to/your-project"]
    }
  }
}
```

Restart Claude Desktop. The tools then appear under the tools (hammer) icon. To serve several repos, add one entry per repo, each with its own name.

## Files

| File | Purpose |
|---|---|
| `config.py` | Model name, loop limit, output size caps, skipped directories |
| `tools.py` | `list_files`, `read_file`, `search_code`, their JSON schemas, and `run_tool` dispatch |
| `eval.py`, `evals/questions.json` | Retrieval eval comparing the tool sets with and without `semantic_search` |
| `mcp_server.py` | MCP server exposing the four tools over stdio |
| `indexer.py` | Chunking, building the Chroma index, and the `semantic_search` tool |
| `agent.py` | The tool-use loop (`run_agent`) |
| `main.py` | Command-line interface |
| `tests/` | pytest tests for the tools, plus loop tests that use a fake client |

## Safety and limits

- Paths are resolved and checked against the repo root. Inputs such as `../`, absolute paths and symlinks that leave the repo are refused.
- The tools never look inside `.git`, `.venv`, `node_modules` and similar folders. Binary files are skipped (a NUL byte in the first 8 KB marks a file as binary).
- Files that may hold secrets are never listed, read, searched or indexed, so keys can't end up in a prompt or in the index. That covers `.env`, `*.pem`, `id_rsa`, and config files with "secret" in the name, such as `secrets.yaml` or `client_secret.json`. Source files such as `secrets_manager.py` and the `.env.example` template stay visible.
- Output caps: about 20k characters per `read_file` call, 50 search matches and 500 listed files. `read_file` numbers its lines and accepts `start_line` / `end_line`, so any part of a long file can be read. When output is cut off, it says which `start_line` to request next.
- Tool errors are returned as `ToolError`, a `str` subclass. The agent loop sets the API's `is_error` flag, and the MCP server sets `isError`, from the type instead of guessing from the text.
- The agent loop uses prompt caching. Each API call resends the whole conversation, and the repeated part is billed at the cheaper cache-read rate.
- Tools return errors as strings, so the model can read the problem and try again.
- The agent stops after `MAX_ITERATIONS` (15) API calls.

## Tests

```bash
python -m pytest -q
```

The tests need no API key: the agent loop is tested with a fake client. The only network access is the one-time download of the embedding model, the first time the indexer tests run. Test settings live in `pyproject.toml`.

One test checks the eval's line ranges against the real requests source. It is skipped until `evals/sample_repo/` exists, so run `python eval.py` once, or clone it as the CI workflow does.

GitHub Actions (`.github/workflows/tests.yml`) runs the suite on every push and pull request, on Ubuntu with Python 3.11 and 3.13 and on Windows with 3.13. It caches the pip packages and the embedding model between runs.
