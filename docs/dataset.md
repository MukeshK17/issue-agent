# Dataset Documentation & Task Record Schema

This document specifies the schema, collection methodology, and verification criteria for task records in `repo-issue-agent`.

---

## 1. Overview & Lifecycle

Tasks represent real-world software engineering bug fixes mined from merged pull requests on `marimo-team/marimo`. Each task links a GitHub issue problem description to a git commit state before the fix, and is evaluated against test cases added or modified in the pull request.

The dataset progresses through three stages:
1. **Raw PR & File Scanning (`dataset/fetch_prs.py`)**: Gathers merged non-bot PRs touching $\le 5$ files with at least one Python source file and one Python test file (`data/pr_records.json`).
2. **Issue Linking & Clean Filtering (`dataset/fetch_issues.py`)**: Resolves linked GitHub issues, excludes issues created after the PR merge commit, removes trivial localization clues, and produces `data/tasks_candidates.json`.
3. **Dynamic Test Verification (`dataset/verify_tasks.py`)**: Runs pytest before and after the fix in isolated checkouts to confirm tests flip from non-passing to passing (`data/verified_tasks.json`).
4. **Frozen Benchmark Partitions (`dataset/split_tasks.py`)**: Partitions verified tasks into `tasks/dev.json` (tuning) and `tasks/test.json` (held-out evaluation).

---

## 2. Task Record Schema

Each task entry in `tasks/dev.json` and `tasks/test.json` conforms to the following schema:

| Field | Type | Description |
|---|---|---|
| `pr` | `integer` | GitHub Pull Request number that resolved the issue. |
| `issue` | `integer` | GitHub Issue number linked to and resolved by the pull request. |
| `issue_title` | `string` | Title of the linked GitHub issue as submitted by the reporter. |
| `issue_body` | `string` | Body text of the issue describing the defect (stripped of environment boilerplate). |
| `title_is_fix` | `boolean` | `true` if the PR title begins with a fix/bug indicator (`fix`, `bug`), `false` otherwise. |
| `mentions_fix_location` | `boolean` | `true` if the issue body explicitly names any changed source file name or relative path. |
| `labels` | `array[string]` | GitHub labels associated with the linked issue (e.g., `["bug"]`). |
| `issue_created_at` | `string` | ISO 8601 timestamp representing when the issue was reported. |
| `pr_title` | `string` | Title of the GitHub pull request. |
| `merged_at` | `string` | ISO 8601 timestamp representing when the pull request was merged. |
| `base_sha` | `string` | Git commit SHA of the base commit immediately preceding the fix. |
| `merge_commit_sha` | `string` | Git commit SHA of the merged pull request. |
| `test_files` | `array[string]` | Relative repository paths to Python test files modified or added in the PR. |
| `source_files` | `array[string]` | Relative repository paths to Python application source files modified in the PR. |
| `fail_to_pass` | `array[string]` | List of pytest test node IDs (`<file>::<test_name>`) that fail before the patch and pass after. |
| `groups` | `array[string]` | Dependency groups required to execute the test suite (e.g. `["test"]`, `["test", "test-optional"]`). |
| `verdict` | `string` | Verification outcome: `"ok"` (clean flips, zero regressions) or `"partial"` (flips with pre-existing environment failures). |

---

## 3. Verification Verdicts

- **`ok`**: All tests identified in `fail_to_pass` failed (or could not be collected) on the pre-fix commit and passed on the merged commit. No other tests in the affected test files failed on the merged commit.
- **`partial`**: Tests flipped from failing to passing, but additional unrelated test failures occurred on the post-fix commit in the execution environment.
- **`no_fail_to_pass`**: No tests flipped state between pre-fix and post-fix runs. Such candidates are excluded from frozen benchmark splits.

---

## 4. Benchmark Partitions & Isolation

- **Development Split (`tasks/dev.json`)**: Open for prompt engineering, retrieval tuning, chunking experiments, and error analysis.
- **Held-Out Evaluation Split (`tasks/test.json`)**: Reserved for final evaluation. Agents and automated scripts must never print, display, or inspect task details in `tasks/test.json`.
