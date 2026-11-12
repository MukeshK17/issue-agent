"""Validate frozen benchmark dataset partitions (tasks/dev.json and tasks/test.json).

Checks required fields, valid dependency groups, non-empty fail_to_pass sets,
disjointness between dev and test sets, and consistent counts.
Adheres to strict privacy rules: never prints contents of tasks/test.json.

Run from repository root:  python3 dataset/validate_tasks.py
"""

import json
import sys
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = {
    "pr",
    "issue",
    "issue_title",
    "issue_body",
    "title_is_fix",
    "mentions_fix_location",
    "labels",
    "issue_created_at",
    "pr_title",
    "merged_at",
    "base_sha",
    "merge_commit_sha",
    "test_files",
    "source_files",
    "fail_to_pass",
    "groups",
    "verdict",
}

VALID_VERDICTS = {"ok", "partial"}


def validate_record_structure(record: dict[str, Any], record_idx: int, split_name: str) -> list[str]:
    """Validate structure and invariant constraints of a task record without leaking content."""
    errors = []
    missing = REQUIRED_FIELDS - set(record.keys())
    if missing:
        errors.append(f"{split_name} record index {record_idx}: missing fields {sorted(missing)}")

    f2p = record.get("fail_to_pass")
    if not isinstance(f2p, list) or len(f2p) == 0:
        errors.append(f"{split_name} record index {record_idx}: fail_to_pass must be a non-empty list")

    groups = record.get("groups")
    if not isinstance(groups, list) or len(groups) == 0 or not all(isinstance(g, str) and g for g in groups):
        errors.append(f"{split_name} record index {record_idx}: groups must be a non-empty list of strings")

    verdict = record.get("verdict")
    if verdict not in VALID_VERDICTS:
        errors.append(f"{split_name} record index {record_idx}: invalid verdict '{verdict}'")

    return errors


def validate_splits(tasks_dir: Path = Path("tasks")) -> bool:
    """Validate dev.json and test.json benchmark partitions."""
    dev_path = tasks_dir / "dev.json"
    test_path = tasks_dir / "test.json"

    if not dev_path.exists():
        print(f"Error: {dev_path} does not exist.", file=sys.stderr)
        return False
    if not test_path.exists():
        print(f"Error: {test_path} does not exist.", file=sys.stderr)
        return False

    dev_data = json.loads(dev_path.read_text(encoding="utf-8"))
    test_data = json.loads(test_path.read_text(encoding="utf-8"))

    errors: list[str] = []

    # 1. Validate dev records
    dev_prs: list[int] = []
    for i, r in enumerate(dev_data):
        errors.extend(validate_record_structure(r, i, "dev"))
        if "pr" in r and isinstance(r["pr"], int):
            dev_prs.append(r["pr"])

    # 2. Validate test records without printing details
    test_prs: list[int] = []
    for i, r in enumerate(test_data):
        errors.extend(validate_record_structure(r, i, "test"))
        if "pr" in r and isinstance(r["pr"], int):
            test_prs.append(r["pr"])

    # 3. Duplicate checks within partitions
    if len(dev_prs) != len(set(dev_prs)):
        errors.append("dev partition contains duplicate PR IDs")
    if len(test_prs) != len(set(test_prs)):
        errors.append("test partition contains duplicate PR IDs")

    # 4. Disjointness check between dev and test
    overlap = set(dev_prs) & set(test_prs)
    if overlap:
        errors.append(f"dev and test partitions overlap! Found {len(overlap)} common PRs")

    # 5. Output summary (never leaking test contents)
    print("--- Task Split Validation Summary ---")
    print(f"Dev tasks count  : {len(dev_data)}")
    print(f"Test tasks count : {len(test_data)}")
    print(f"Total tasks count: {len(dev_data) + len(test_data)}")
    print(f"Unique PR IDs    : {len(set(dev_prs) | set(test_prs))}")
    print(f"Disjoint splits  : {'Yes' if not overlap else 'No'}")

    if errors:
        print(f"\nValidation FAILED with {len(errors)} error(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return False

    print("\nValidation PASSED successfully.")
    return True


def main() -> None:
    success = validate_splits()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
