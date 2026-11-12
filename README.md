# repo-issue-agent

A small-scale study of retrieval and LLM agents for resolving GitHub issues on a single open-source Python repository ([marimo](https://github.com/marimo-team/marimo)).

**Status: work in progress.** The task dataset is built and verified. There are no retrieval or agent results yet.

## Problem

Maintainers and new contributors both spend a lot of time on issue triage: working out which part of the codebase an issue touches, whether something similar has been reported or fixed before, and what a fix might look like.

## Question

For one mid-sized Python repository, how well can retrieval over its code and issue history locate the relevant files for a new issue, and how far can an LLM agent built on that retrieval get toward a patch that passes the repository's tests?

## Research questions

1. **Retrieval:** Does hybrid retrieval (BM25 plus embeddings) locate the right files better than either alone? Does code-aware chunking beat fixed-size chunks?
2. **Agent:** What does a tool-using loop add over a single prompt with retrieved context?
3. **Feedback:** Does letting the agent run the existing tests and retry improve patch success?
4. **Pipeline vs. exploration:** Does a fixed retrieval pipeline beat an agent that explores the repo with plain search tools?
5. **Failures:** What are the most common ways it fails?

## Dataset (built so far)

Source: merged, non-bot pull requests of `marimo-team/marimo`, newest 1,500 at collection time (November 2026).

A PR becomes a candidate task when it:
- links an issue it fixes ("fixes/closes/resolves #N" in its title or body),
- changes 5 or fewer files,
- changes at least one Python source file and one Python test file.

| Step | Count |
|---|---|
| Merged non-bot PRs scanned | 1,500 |
| Candidate PRs (all filters above) | 145 |
| Candidate tasks after validating the linked issue | 143 |
| "Clean pool": fix-style PR title, and the issue text does not name a changed file | 72 |

**Verification.** For each task in the clean pool, the PR's test files are run on the commit before the fix and on the fixed commit. A test counts as fail-to-pass if it does not pass before the fix (including when its file cannot be loaded) and passes after.

| Verdict (72 tasks) | Count | Meaning |
|---|---|---|
| ok | 55 | tests flip from not-passing to passing, nothing else fails after |
| partial | 11 | some tests flip, but other tests in the same files fail even on the fixed commit in this environment |
| no fail-to-pass | 6 | nothing flipped, so the task cannot be scored; excluded |

Each task records which dependency groups its tests were run with, and the same groups must be used when scoring.

**Not final.** The dev/test split has not been frozen. Numbers will change if the filters change.

## Evaluation plan

- Dev set for tuning, test set run once at the end.
- Only code and issues from before each task's base commit are indexed, to avoid leakage.
- The agent never sees the real fix or its tests.
- Metrics: recall@5 and recall@10 on changed files; fraction of tasks where the fail-to-pass tests pass; cost and steps per task.

## Non-goals

- Not a general solution across repos or languages.
- Not comparable to the SWE-bench leaderboard.
- No autonomous PR submission. A human reads, tests, and owns any change sent upstream.
- No model training or fine-tuning.

## Limitations

- Small sample (tens of tasks), so differences between variants will be noisy.
- The model may have seen the repository during training, which could inflate results.
- Some issue texts name the file or function to change, which makes retrieval easier. The clean pool removes cases where a file path or file name is named, but not cases that only name a function or module.
- Some PRs in the repository were written by coding agents. They are not yet tracked separately.
- The link between issues and PRs relies on keywords in the PR text, so fixes that were not linked this way are missed.
- Tasks were verified on one machine (Linux, Python 3.13).
- The scripts currently hard-code marimo's settings (repository name, source and test paths, test command, a PR-template placeholder). Results describe marimo only.

## Using it on another repository (planned)

The method is meant to carry over to other Python repositories that use pytest, but only marimo has been tried. The plan is one small config file per repository, for example `configs/<repo>.toml`, holding the values that differ between projects:

- owner and repository name, and the default branch
- where Python source and tests live (path prefixes)
- the test command and any optional dependency groups
- fake issue numbers that come from a PR template
- the maximum number of changed files per task

Each script would take `--config <file>` and write to `data/<repo>/`, so two repositories never overwrite each other. Shared parts: the pipeline, retrieval, agent, and scoring code.

Limits: a repository with another test runner or another language needs a different test-running step, not only a config. Anyone adding a repository should run the verification on one task by hand first. This is not implemented yet. It is planned for after the first end-to-end results on marimo, and a second repository would be the real test of whether the method generalizes.

## How to run the dataset scripts

Requires Python, [uv](https://docs.astral.sh/uv/), and a GitHub token with no scopes.

```
pip install -r requirements.txt
echo "GITHUB_TOKEN=<your token>" > .env          # .env is gitignored; never commit it
git clone https://github.com/marimo-team/marimo.git data/marimo   # full history needed

python3 dataset/fetch_prs.py          # scan merged PRs, count candidate tasks
python3 dataset/fetch_issues.py       # validate linked issues, build data/tasks_candidates.json
python3 dataset/verify_tasks.py       # fail-before / pass-after check (add --optional, --redo)
```

All scripts run from the repository root. `data/` is gitignored.

## Repository layout

```
dataset/     scripts that build and verify the tasks
scratch/     practice and one-off scripts
tasks/       frozen dev/test task files (to be added)
data/        raw API data and the marimo clone (gitignored)
.github/     CI (lint) and Dependabot config
```

Planned: `retrieval/`, `agent/`, `mcp_server/`, `evals/`, `configs/`.

## Roadmap

- [x] GitHub API access, repository and CI set up
- [x] Choose the target repository (marimo)
- [x] Collect candidate tasks and validate linked issues
- [x] Verify tasks by running tests before and after each fix
- [ ] Freeze the dev/test split
- [ ] Retrieval: scoring function, BM25 baseline, code-aware chunking, embeddings, hybrid
- [ ] Agent: single-prompt baseline, tool loop, test feedback
- [ ] MCP server
- [ ] Evaluation on the held-out test set and failure analysis
- [ ] Move repository-specific settings into per-repository configs and run a second repository

## Related work

This project follows existing work and does not claim novelty:

- SWE-bench (Jimenez et al.), the benchmark this setup is modeled on
- Agentless, a localization-then-repair pipeline without agent scaffolding
- SWE-agent and related agent systems

## License

See [LICENSE](LICENSE).