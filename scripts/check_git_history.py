
"""Validate the Zomato capstone Git history requirements."""

from __future__ import annotations

import subprocess
import sys
from collections import Counter
from datetime import date

MIN_COMMITS = 12
MIN_ACTIVE_DAYS = 8
MIN_MESSAGE_WORDS = 5

START_DATE = date(2026, 12, 1)
END_DATE = date(2026, 12, 20)


def get_commits() -> list[dict[str, str]]:
    """Read commit hashes, dates and subjects from Git."""
    result = subprocess.run(
        [
            "git",
            "log",
            "main",
            "--format=%H%x09%ad%x09%s",
            "--date=short",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )

    commits = []
    for line in result.stdout.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue

        commit_hash, commit_date, subject = parts
        commits.append(
            {
                "hash": commit_hash,
                "date": commit_date,
                "subject": subject.strip(),
            }
        )

    return commits


def main() -> int:
    try:
        commits = get_commits()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"ERROR: Could not read Git history: {exc}")
        return 2

    if not commits:
        print("FAIL: No Git commits found.")
        return 1

    # Use all commits for the count and message checks.
    # Count qualifying development days only within the project window.
    window_commits = [
        commit
        for commit in commits
        if START_DATE <= date.fromisoformat(commit["date"]) <= END_DATE
    ]

    active_days = sorted({commit["date"] for commit in window_commits})
    date_counts = Counter(commit["date"] for commit in window_commits)

    short_messages = [
        commit
        for commit in commits
        if len(commit["subject"].split()) < MIN_MESSAGE_WORDS
    ]

    checks = {
        "Minimum commit count": len(commits) >= MIN_COMMITS,
        "Minimum active days in project window": len(active_days) >= MIN_ACTIVE_DAYS,
        "All commit messages have at least five words": not short_messages,
    }

    print("\n=== Git History Verification ===")
    print(f"Total commits (all history): {len(commits)}")
    print(f"Commits in project window: {len(window_commits)}")
    print(f"Distinct active days: {len(active_days)}")

    print("\nActive development dates:")
    for day in active_days:
        print(f"  {day}: {date_counts[day]} commit(s)")

    print("\nCommit messages shorter than five words:")
    if short_messages:
        for commit in short_messages:
            print(
                f"  {commit['hash'][:8]} | "
                f"{commit['date']} | {commit['subject']}"
            )
    else:
        print("  None")

    print("\nRequirement results:")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}: {name}")

    if all(checks.values()):
        print("\nOVERALL RESULT: PASS")
        return 0

    print("\nOVERALL RESULT: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())

