# Agent Guidelines & Engineering Standards

This document establishes operational conventions, engineering standards, and security constraints for autonomous and assisted AI engineering agents working on `repo-issue-agent`.

---

## 1. Project Overview & Scope

`repo-issue-agent` is an empirical benchmark and research platform investigating retrieval-augmented code generation and autonomous LLM agents for resolving GitHub issues on mid-sized Python repositories (specifically targetting `marimo-team/marimo` with architectural hooks for multi-repository expansion).

### Core Pipeline Components
- **Dataset Collection & Triage**: High-precision filtering of merged pull requests, linked issues, and file modifications (`dataset/`).
- **Verification Engine**: Dynamic pre-fix / post-fix test execution verifying fail-to-pass flips within isolated clones (`dataset/verify_tasks.py`).
- **Benchmark Partitions**: Frozen dev and held-out test splits (`tasks/dev.json`, `tasks/test.json`).
- **Planned Modules**: Modular hybrid retrieval (BM25 + vector search), tool-augmented agent loops, MCP servers, and comprehensive evaluation harnesses.

---

## 2. Hard Security & Data Integrity Boundaries

To guarantee benchmark integrity, reproducibility, and prevent data contamination:

1. **Confidentiality & Secret Protection**:
   - Never inspect, log, or commit `.env`, API credentials, GitHub personal access tokens, or host environment secrets.
   - Never commit runtime or cached artifacts residing in `data/`.
2. **Held-Out Test Set Isolation**:
   - `tasks/test.json` represents an untainted benchmark evaluation set.
   - Agents must **never** inspect task details, read patches, or print the contents of `tasks/test.json`.
   - Operations on `tasks/test.json` are strictly restricted to verifying record counts and checking PR ID disjointness against `tasks/dev.json`.
3. **Execution Safety**:
   - Destructive Git commands (e.g., `git reset --hard`, `git checkout --force`) are strictly confined to the sandboxed clone directory `data/marimo`.
   - Never execute destructive operations on the root repository.
4. **Staging Discipline**:
   - Always stage explicitly by file path (`git add <file>`). Never execute bulk commands like `git add .` or `git add -A`.

---

## 3. Engineering & Development Practices

- **Atomic, Granular Commits**:
  - Maximum of **two related files** per commit.
  - Commit messages must be concise, descriptive, and follow conventional commit formats (e.g., `feat(dataset): ...`, `refactor(github): ...`, `test(helpers): ...`).
- **Code Standards & Linting**:
  - Target Python 3.12+ for repository utilities and benchmarking harnesses.
  - Strict linting: all code must pass `ruff check .` with zero warnings.
  - Type annotations and clear docstrings should accompany all public functions and data models.
- **Architectural Extensibility**:
  - Write modular, importable components with minimal global side effects.
  - Maintain defensive coding patterns and preserve extensible configuration seams (e.g., support for per-repo configuration files such as `configs/<repo>.toml`).
- **Network Decoupling in Tests**:
  - All unit tests (`tests/`) must run entirely offline without network access or live API tokens. Mock network responses and external subprocess calls where appropriate.

---

## 4. Branches and PRs

- **Branching Strategy**:
  - Major feature additions and architectural changes must be developed on dedicated feature branches branched off `main` (e.g., `feat/<feature-name>`).
  - Small fixes or single-task refactors can be committed directly to development branches as specified by maintainers.
- **Pull Request Protocol**:
  - Before opening a PR or pushing to remote, ensure:
    1. Code passes lint checks (`ruff check .`).
    2. All unit tests pass locally (`pytest`).
    3. Task datasets validate cleanly if applicable (`python dataset/validate_tasks.py`).
    4. No untracked cache files, secrets, or data dumps are included.
  - Pull requests should clearly outline what changed, how it was verified, and link any corresponding issue numbers.

