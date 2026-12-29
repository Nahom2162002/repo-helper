# repo-helper

An agent that answers questions about a codebase, from the command line or from a website that works on any public GitHub repo. It uses the Anthropic Claude API with tool use, and the agent loop is written by hand, without an agent framework.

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
pip install -r requirements-dev.txt
```

`requirements.txt` holds only what the CLI and the website need (it is what Vercel installs). `requirements-dev.txt` adds semantic search, the MCP server and pytest.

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
python eval.py --questions evals/questions_pip.json   # larger repo: pypa/pip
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
- **Semantic search makes no measurable difference on this repo.** Both configs reach 100% and differ by less than half a tool call. requests has about 18 well-named source files, so `search_code` followed by `read_file` at the matching line is enough. Measuring what RAG adds needs a larger repo with less obvious file names. The next section does that.

### Larger repo: pypa/pip

`evals/questions_pip.json` asks 15 questions about [pypa/pip](https://github.com/pypa/pip) at tag `26.2.2`. The repo has 1,045 files: 652 Python files, 250 of them vendored libraries, giving 10,346 index chunks against 884 for requests. That's more than `list_files` can show at once (500 entries), common words return many `search_code` matches, and many file names don't describe what they do. Two answers are inside vendored code (`_vendor/packaging`). The line ranges were generated from the pinned source with Python's `ast` module.

Run with `claude-haiku-5-5`, 15 questions × 2 configs × 2 repeats, about $0.26 in total:

| | Baseline | Semantic: all runs | Semantic: runs that used it (16) | Semantic: runs that didn't (14) |
|---|---|---|---|---|
| Read answer accuracy | 100% | 100% | 100% | 100% |
| Avg tool calls | 11.4 | 10.9 | **9.3** | 12.8 |
| Median tool calls | 10.5 | – | 8.0 | 10.5 |
| Avg cost per question | $0.0045 | $0.0040 | **$0.0031** | $0.0050 |
| Avg seconds | 17.6 | 16.6 | – | – |

What the results show:
- **Accuracy doesn't separate the configs.** Both still reach 100%. Given enough tool calls, `search_code` → `read_file` finds the answer even in a repo this size. The difference is how fast the agent gets there.
- **When the model used `semantic_search`, it got there faster:** 18% fewer tool calls and 31% lower cost than baseline. The biggest gains were on questions whose answers sit in unhelpfully named files: `wheel-compat` (15 → 7.5 calls), `best-candidate` (16.5 → 12) and `http-cache` (18.5 → 14).
- **But the model chose it in only 53% of runs,** so the overall gain shrinks to about 4%. Runs that skipped it behaved like baseline runs.
- **Memorization check:** none of the 60 runs opened a file as its first action. Every run started with `list_files` or a search, so the model wasn't simply recalling where pip keeps things.

Caveats:
- **Two repeats is a small sample.** On questions where neither config used `semantic_search`, tool calls still differed by up to ±3.5 between configs, so per-question differences smaller than that are noise.
- **The used / didn't-use split isn't randomized.** The model decided when to use the tool, and it may have picked it for questions where it helps most.

### Semantic-first experiment

Does the 18% gain hold when the model always uses `semantic_search`? The `semantic-first` config has the same tools as `semantic` and adds one paragraph to the system prompt (`SEMANTIC_FIRST_PROMPT` in `agent.py`): when a question describes behaviour rather than naming an identifier, start with `semantic_search`. Nothing else changes.

```bash
python eval.py --questions evals/questions_pip.json --config semantic-first --repeats 2
```

Pip questions, 2 repeats, compared with the runs above:

| | Baseline | Semantic | Semantic-first |
|---|---|---|---|
| Used `semantic_search` | – | 53% | **100%** |
| Read answer accuracy | 100% | 100% | 100% |
| Avg tool calls | 11.4 | 10.9 | **10.2** (−11%) |
| Median tool calls | 10.5 | 8.5 | 9.0 |
| Trimmed mean tool calls (10% each end) | 11.1 | 10.2 | **9.4** (−15%) |
| Avg cost per question | $0.0045 | $0.0040 | $0.0040 (−11%) |
| Avg seconds | 17.6 | 16.6 | 15.5 (−12%) |

What it shows:
- **The prompt changed behaviour as intended.** `semantic_search` use went from 53% of runs to 100%.
- **Using it every time gives a real but smaller gain than the 18% suggested:** about 11% fewer tool calls on average, 15% on a trimmed mean. Per question, semantic-first needed more than one call fewer on 7 questions, more than one call more on 2, and about the same on 6.
- **Much of the earlier 18% was selection.** When the model chose the tool itself, it tended to choose it where it helps most. Forcing it everywhere also costs on some questions. `config-files` went from 6 to 12.5 calls, because its answer is in `configuration.py`, where the file name and `search_code` already point straight to it.
- **Not statistically proven yet.** Resampling questions (bootstrap), the difference from baseline is −1.2 tool calls per question, with a 95% interval of [−2.9, +0.5]. That interval includes zero, so 2 repeats per question can't rule out noise. 5+ repeats per config would settle it.

Conclusion: on a large repo, semantic search modestly reduces the work needed to find an answer. Guidance on *when* to use it matters: blanket "semantic first" helps on conceptual questions and hurts where a file name already gives the answer away. The default prompt stays unchanged until a larger run shows the gain is real.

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

## Website

`app.py` is a small Flask app: paste a public GitHub repo (`owner/repo` or its URL), ask a question, and watch the agent's tool calls stream in before the answer arrives. File citations link to GitHub at the exact commit that was read.

```bash
flask --app app run        # then open http://127.0.0.1:5000
```

How a request is handled:

1. The question (500 characters max) and repo name are checked, then the daily quota.
2. `github_repo.py` downloads the repo's tarball from `github.com/<owner>/<repo>/archive/HEAD.tar.gz` (no git and no GitHub API token needed). The commit SHA comes from the redirect URL. Extraction writes regular files only, refuses paths that escape the folder, and stops past 50 MB downloaded, 5,000 files or 250 MB extracted. Repos are cached in the temp folder for 15 minutes.
3. The agent runs with `list_files`, `read_file` and `search_code`, capped at 12 API calls, and its progress streams to the browser as server-sent events.

The website leaves out `semantic_search`: Chroma and its embedding model are too large for a serverless function, and indexing every repo on demand would be slow. The eval above shows the baseline tools still reach 100% on both repos.

### Cost limits

The site uses your API key, so `ratelimit.py` caps usage: 10 questions per visitor per day and 300 for the whole site. Visitors are counted by a salted hash of their IP address, never the IP itself. At about $0.002–0.005 per question with Haiku, the global cap keeps the worst case near $1.50 a day. Also set a monthly spend limit in the Anthropic Console as a backstop.

Counts are kept in Upstash Redis when it is configured, and in memory for local runs. On Vercel, if Redis is missing or unreachable, the site refuses questions (503) rather than running without limits.

### Deploy to Vercel

1. In Vercel, **Add New → Project** and import this GitHub repo. Vercel detects Flask from `app.py` and installs `requirements.txt`. No build settings are needed.
2. Under **Settings → Environment Variables**, add `ANTHROPIC_API_KEY`.
3. Under **Storage**, add **Upstash for Redis** (from the Marketplace) and connect it to the project. This sets `KV_REST_API_URL` and `KV_REST_API_TOKEN`.
4. Optional variables: `RATE_LIMIT_SALT` (any random string), `PER_IP_DAILY_LIMIT` and `GLOBAL_DAILY_LIMIT`.
5. Redeploy so the variables take effect.

`vercel.json` allows each request up to 120 seconds and leaves the tests and evals out of the bundle.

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
| `app.py`, `templates/index.html` | The website: Flask routes, streaming, and the single-page UI |
| `github_repo.py` | Parsing GitHub repo names, downloading and safely extracting tarballs, the repo cache |
| `ratelimit.py` | Daily per-visitor and site-wide quotas (Upstash Redis or in memory) |
| `vercel.json` | Vercel function settings |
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

The tests need no API key and make no calls to GitHub or Redis: the agent loop and the website use a fake client, a fake GitHub and an in-memory limiter. The only network access is the one-time download of the embedding model, the first time the indexer tests run. Test settings live in `pyproject.toml`.

One test checks the eval's line ranges against the real requests source. It is skipped until `evals/sample_repo/` exists, so run `python eval.py` once, or clone it as the CI workflow does.

GitHub Actions (`.github/workflows/tests.yml`) runs the suite on every push and pull request, on Ubuntu with Python 3.11 and 3.13 and on Windows with 3.13. It caches the pip packages and the embedding model between runs.
