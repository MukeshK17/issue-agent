# Benchmark Report — NVIDIA Nemotron 3 Ultra (`v1.2.0`)

- **Version:** `v1.2.0`
- **Date & Time:** `2026-12-06 18:25 IST (+05:30)`
- **Model:** `nvidia/nemotron-3-ultra-550b-a55b` (NVIDIA NIM, `https://integrate.api.nvidia.com/v1`)
- **Target Repo (Level 1):** `ashita-ai/conduit` (`data/conduit_dev.json`, `configs/conduit.toml`)
- **Strategy:** `react_repair` (`max_turns=6` with forced patch-only final turn + `max_retries=2` repair loop + `--retrieve-context`)

---

## 1. Progression Across Versions (README-Ready Numbers)

| Version | Repo | Strategy | Resolved | Resolve Rate | Key Milestone |
| --- | --- | --- | --- | --- | --- |
| `v1.0.0` | `marimo` | `repair_loop` / `react` | `0/5` / `0/3` | `0.0%` | Identified `60s` timeout, `8k` truncation, missing line numbers |
| `v1.1.0` | `marimo` | `react` (`32k` budget) | `0/3` | `0.0%` | Eliminated timeouts; identified unified-diff `+` prefix drops |
| `v1.2.0` (PR #153 + #155) | `conduit` | `react` (`max_turns=6`, forced patch) | `1/3` | `33.3%` | First real `applied: true` (`252`, `246`) & `resolved: true` (`246`) |
| **`v1.2.0` (`react_repair`)** | **`conduit`** | **`react_repair` (`5` verified tasks)** | **`2/5`** | **`40.0%`** | **`PR 261` & `PR 246` both applied cleanly & passed all `fail_to_pass` tests** |

---

## 2. Per-Task Breakdown (`data/conduit_dev.json`, 5 Tasks)

| PR | Issue Summary | Run 1 (`react_repair_5`) | Run 2 (`react_repair_v2`) | Notes |
| --- | --- | --- | --- | --- |
| `261` | Add error codes to exception classes | **`resolved: true`** | **`resolved: true`** | Recovered via `repair_loop` after initial `apply_diff` failure |
| `252` | Add deprecation warnings for deprecated properties | `applied: false` (`hybrid_router.py` hunk) | `applied: false` (`hybrid_router.py` `SEARCH` mismatch) | Target lines in `hybrid_router.py` > line 120 |
| `246` | Remove deprecated `get_model_prices()` N+1 query | **`resolved: true`** | **`resolved: true`** | Solved in `react` + passed all `fail_to_pass` tests |
| `245` | Add input validation with length limits & Unicode | `applied: false` (`models.py` `SEARCH` mismatch) | `Read timed out (180s)` | Long reasoning/network latency on NIM |
| `235` | Add metrics export endpoint (Prometheus format) | `applied: false` (`routes.py` `SEARCH` mismatch) | `applied: false` (`routes.py` `SEARCH` mismatch) | Target lines in `routes.py` > line 120 |

---

## 3. Changes Included in `v1.2.0`

- `agent/diff_applier.py`: Added `SEARCH/REPLACE` parser/converter, full-file + `rstrip()` + unique-`strip()` indent fallback.
- `agent/react_loop.py`: Added forced patch-only final turn at `max_turns=6` and `initial_context` seeding.
- `agent/repair_loop.py`: Propagated `initial_error`/`patch_err` and injected line-numbered file excerpts on `apply_error`.
- `evals/eval_agent.py` & `agent/eval_patch.py`: Added `react_repair`, `base_sha` checkout before retrieval, `--config` forwarding, and `-e .venv` preservation during `git clean -fdx`.
- `dataset/verify_tasks.py`: Stored per-repo `verified_tasks.json` and passed `--no-sync` when `.venv` exists.
