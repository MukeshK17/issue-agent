# issue-agent

An empirical benchmark and autonomous engineering platform investigating retrieval-augmented code localization, multi-turn LLM agents, and automated open-source issue resolution.

Target repository: [`marimo-team/marimo`](https://github.com/marimo-team/marimo), with declarative multi-repository configuration for other Python repositories (e.g. [`pallets/flask`](https://github.com/pallets/flask), [`Textualize/rich`](https://github.com/Textualize/rich)).

---

## Live Issue Resolution CLI & Quickstart

`issue-agent` can ingest live GitHub issues, retrieve relevant code context, generate and verify patches, enforce path & spend guardrails, and open draft Pull Requests via `gh`:

```bash
# Dry-run with a local Ollama model ($0 API cost, previews patch & PR without pushing)
python -m cli.solve_issue \
  --issue https://github.com/marimo-team/marimo/issues/<ISSUE_NUMBER> \
  --repo-dir data/marimo \
  --provider ollama \
  --model qwen2.5-coder:7b \
  --strategy react \
  --dry-run

# Run with an OpenAI-compatible model and open a draft PR (default)
python -m cli.solve_issue \
  --issue pallets/flask#<ISSUE_NUMBER> \
  --repo-dir data/flask \
  --provider openai \
  --model gpt-4o-mini \
  --strategy repair \
  --test-files tests/test_basic.py \
  --max-cost-usd 0.50
```

### MCP Server & LangGraph Orchestration

- **Official MCP Server** ([`mcp_server/server.py`](mcp_server/server.py)): Exposes sandboxed `read_file`, `search_code`, `list_dir`, `search_bm25`, and `check_patch` tools over the Model Context Protocol (`pip install mcp`, testable with `npx @modelcontextprotocol/inspector python -m mcp_server.server --repo-dir data/marimo`).
- **LangGraph State Machine** ([`agent/graph.py`](agent/graph.py)): Stateful `AgentGraphState` workflow (`retrieve` → `solve` → `validate` → conditional `repair` / `END`) with a zero-dependency pure-Python fallback executor.

---

## Benchmark Dataset

The benchmark is constructed from merged, non-bot pull requests qualifying under strict reproducibility and clean-room constraints:
- Links an issue it resolves (`fixes #N`, `closes #N`).
- Touches 5 or fewer files (at least one Python source file and one Python test file).
- Clean pool: fix-style PR title, where the issue text does not explicitly name the target file path.
- **Dynamic Verification**: Every task executes in an isolated Git clone before and after the fix. A task qualifies only if tests fail on the base commit and pass on the resolved commit (**fail-to-pass flip**).

### Dataset Partitioning

The dataset is frozen and partitioned into disjoint sets:
- **`tasks/dev.json`**: 20 tasks for development, prompt engineering, and hyperparameter tuning.
- **`tasks/test.json`**: 46 held-out tasks reserved strictly for final unassisted evaluation.

---

## Retrieval Baseline Performance (Dev Split)

Evaluated across the 20 tasks in `tasks/dev.json` using exact codebase snapshotting at each task's `base_sha`:

| Strategy | Chunking Method | Recall@1 | Recall@5 | Recall@10 | HitRate@10 | MRR |
|---|---|---|---|---|---|---|
| **Whole-File BM25** | Entire file (`--strategy file`) | 5.0% | 31.7% | 36.7% | 40.0% | 0.2541 |
| **AST-Chunked BM25** | Function/class boundaries (`--strategy ast`) | 7.5% | 32.5% | **45.4%** | **50.0%** | **0.2566** |
| **Hybrid BM25+AST** | Reciprocal Rank Fusion (`--strategy hybrid`) | 7.5% | 35.0% | **46.7%** | **50.0%** | **0.2612** |

*Key finding*: AST-aware chunking outperforms whole-file retrieval by **+8.7% Recall@10**, and reciprocal rank fusion of whole-file and AST chunks yields the highest overall localization accuracy.

---

## Agent Resolution Benchmarks (Multi-Repo)

Evaluated end-to-end using `evals/eval_agent.py` with `nvidia/nemotron-3-ultra-550b-a55b` (`react_repair` + `--retrieve-context` + `SEARCH/REPLACE`):

| Repository | Split / Scope | Strategy | Applied | Resolved | Notes |
|---|---|---|---|---|---|
| `ashita-ai/conduit` | 3 dev tasks | `zero_shot` | 1 / 3 (33.3%) | 0 / 3 (0.0%) | Baseline |
| `ashita-ai/conduit` | 11 dev tasks | `react_repair` | 5 / 11 (45.5% baseline, 8 / 11 peak) | **3 / 11 (27.3%)** | **4 / 11 (36.4%)** unique PRs resolved across runs (`#261`, `#246`, `#229`, `#227`) |
| `Textualize/rich` | 5 smoke tasks | `react_repair` | 3 / 5 (60.0%) | **2 / 5 (40.0%)** | `#3063`, `#3067` |
| `Textualize/rich` | 63 dev tasks (`43 ok`, `20 partial`) | `react_repair` | 44 / 63 (69.8%) | **31 / 63 (49.2%)** | **23 / 43 (53.5%)** on verified `ok` tasks (82.1% pass rate once applied); 0 timeouts / 0 `429`s with SSE streaming + pacing |
| `marimo-team/marimo` | 20 dev tasks (`tasks/dev.json`) | `react_repair` | 6 / 20 (30.0%) | **2 / 20 (10.0%)** | **3 / 20 (15.0%)** cumulative (`#9812`, `#10239`, `#10341`) after `RLIMIT_DATA` fix |

---

## Multi-Repository Configuration (`configs/*.toml`)

The platform decouples repository-specific paths, test commands, and filters using declarative TOML schemas:

- `configs/marimo.toml`: Active benchmark configuration for `marimo-team/marimo`.
- `configs/flask.toml`: Configuration for `pallets/flask`.
- `configs/rich.toml`: Configuration for `Textualize/rich`.
- `configs/example.toml`: Template schema for onboarding new repositories.

All CLI utilities support `--config` (accepting either a path or repo name like `flask`):

```bash
# Evaluate retrieval with custom repo configuration
python3 evals/eval_retrieval.py --config configs/marimo.toml --strategy ast

# Run unified benchmark comparison suite
python3 scripts/run_retrieval_benchmarks.py --config configs/marimo.toml

# Evaluate agent strategies on tasks/dev.json
python3 evals/eval_agent.py --strategy zero_shot --limit 5

# Grid search BM25 hyperparameters (k1 and b)
python3 evals/tune_bm25.py --config configs/marimo.toml --k1 1.2 1.5 1.8 --b 0.5 0.75
```

---

## Repository Structure

```
├── cli/                   # End-to-end live issue resolution CLI
│   └── solve_issue.py     # Live issue ingestion, retrieval, solve, safety & PR runner
├── mcp_server/            # Official Model Context Protocol (MCP) server
│   └── server.py          # Sandboxed read_file, search_code, list_dir, search_bm25, check_patch
├── configs/               # Declarative repository schemas (marimo.toml, flask.toml, rich.toml, example.toml)
├── dataset/               # Pipeline for PR collection, issue linking, and fail-to-pass verification
│   ├── config.py          # Strongly-typed RepoConfig parser and multi-repo resolver
│   ├── github_client.py   # Shared GitHub API client with rate-limit backoff & retries
│   ├── fetch_prs.py       # Scans merged candidate PRs
│   ├── fetch_issues.py    # Fetches and validates linked issue descriptions
│   ├── verify_tasks.py    # Dynamic pre-fix / post-fix test execution runner
│   ├── split_tasks.py     # Leakage-free dev/test splitter
│   └── validate_tasks.py  # CI benchmark integrity validator
├── retrieval/             # Code indexing, chunking, and hybrid search engines
│   ├── snapshot.py        # In-memory git tree snapshotting at commit SHA
│   ├── tokenizer.py       # Code-aware camelCase and snake_case identifier splitter
│   ├── chunking.py        # AST, Tree-sitter dispatch, and sliding-window chunking
│   ├── treesitter_chunker.py # Multi-language syntax chunking (.py, .js, .ts, .tsx, .md)
│   ├── bm25.py            # Okapi BM25 and BM25+ with delta lower-bound shift
│   ├── dense.py           # Dense vector encoder protocol & sentence-transformers adapter
│   ├── prf.py             # Pseudo-relevance feedback (Rocchio) query expansion
│   ├── query_expansion.py # Traceback, error signature, and symbol booster
│   ├── hybrid.py          # Reciprocal Rank Fusion (RRF) rank combiner
│   ├── dedup.py           # Cosine, Jaccard, and line-span chunk deduplication
│   ├── reranker.py        # Cross-encoder two-stage candidate reranker
│   └── pipeline.py        # Unified HybridRetrievalPipeline orchestrator
├── agent/                 # Autonomous patch synthesis, safety, and verification modules
│   ├── llm.py             # Unified LLMProvider (Mock, OpenAICompatible, OllamaProvider)
│   ├── tools.py           # Sandboxed read-only RepoInspector tools
│   ├── parser.py          # Structured tool-call parser and executor
│   ├── context_budget.py  # Context window allocator with snippet deduplication
│   ├── zero_shot.py       # Single-prompt zero-shot baseline solver
│   ├── react_loop.py      # Multi-turn ReAct tool-augmented execution loop
│   ├── eval_patch.py      # Isolated checkout patch evaluator and regression detector
│   ├── repair_loop.py     # Test-feedback iterative patch repair loop
│   ├── graph.py           # LangGraph-compatible stateful workflow orchestrator
│   ├── live_issue.py      # Live GitHub issue & comment fetcher and normalizer
│   ├── safety.py          # Path allow/deny guardrails and SpendBudgetGuard
│   ├── git_pr.py          # Automated git branch, explicit staging, commit & draft PR submitter
│   ├── patch.py           # Git-native diff normalization, path/symlink/hardlink guards & apply
│   ├── diff_applier.py    # Transactional unified diff applier with fuzzy hunk fallback
│   ├── syntax_guard.py    # In-memory and on-disk Python AST syntax validator
│   └── telemetry.py       # Multi-model token usage, latency, and cost telemetry
├── evals/                 # Benchmark metrics, diagnostics, and quality gates
│   ├── metrics.py         # Recall@k, HitRate@k, MRR, and Rank-Biased Precision (RBP)
│   ├── eval_retrieval.py  # Retrieval benchmark runner on tasks/dev.json
│   ├── eval_agent.py      # Agent strategy benchmark runner on tasks/dev.json
│   ├── check_regression.py# Non-regression gate against baseline metric artifacts
│   ├── generate_report.py # Markdown benchmark comparison report generator
│   ├── analyze_failures.py# Diagnostics classifying lexical mismatches vs ranking distractors
│   ├── tune_bm25.py       # Fast BM25 parameter grid search
│   └── export_badges.py   # Shields.io endpoint badge generator
├── scripts/               # Unified orchestration and automation CLI tools
│   └── run_retrieval_benchmarks.py # Multi-strategy benchmark comparison runner
├── tasks/                 # Frozen benchmark splits (dev.json, held-out test.json)
└── tests/                 # 280 offline unit, property-fuzz, and integration tests
```

---

## Development & Testing

Requires Python 3.12+.

```bash
# Setup virtual environment and dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run offline unit test suite (100% network socket blocked)
pytest

# Run static type analysis (strict mypy)
make type-check

# Run linter
make lint
```

### Quality & Safety Gates

Continuous integration enforces 6 automated gates on every pull request:
1. **Code Quality & Lint**: `ruff check .` with zero warnings and bytecode compile check.
2. **Security & Data Integrity**: Asserts no `.env`, credentials, or cached artifacts in `data/` are tracked.
3. **Static Type Analysis**: Strict `mypy` across all packages.
4. **Unit Tests & Hermetic Socket Guard**: `pytest` running with `pytest-socket` (all live internet access blocked) and `--cov-fail-under=85` (current suite: **280 passed**, ~93% coverage).
5. **Retrieval & Agent Non-Regression Audit**: Targeted regression & report-generation verification.
6. **Validate Task Splits**: Verifies task schema consistency and disjointness between dev and test sets.

---

## License

See [LICENSE](LICENSE).
