## Summary

<!-- Briefly describe what changes are introduced and link related issues (e.g. Fixes #123) -->

## What Changed

- 

## How It Was Checked

- [ ] Unit tests pass locally (`pytest`)
- [ ] Task split validation passes (`python dataset/validate_tasks.py`)
- [ ] Linter is green with zero warnings (`ruff check .`)

## Safety & Data Integrity Checklist

- [ ] No `.env`, API credentials, or personal access tokens are included
- [ ] No local caches, temporary dumps, or runtime artifacts under `data/` are committed
- [ ] Never inspected or leaked details of `tasks/test.json` (held-out test split)
- [ ] Max 2 related files per commit rule observed
