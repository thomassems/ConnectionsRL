"""Keep a long LLM run safe from crashes, and let ``--resume`` finish it.

After each puzzle the run appends one JSON line to a progress file next to
the report. The first line holds the run's metadata. ``--resume`` reads the
file, checks that the settings still match, and skips the finished puzzles.
A puzzle that hit a provider error is not finished, so a resume replays it.

The file reads and writes are kept in small functions at the bottom; the
decisions above them are pure.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

_FINISHED_STATUSES = frozenset({"won", "lost"})
# Metadata that may differ between the first start and a resume.
_RESUME_IGNORED = frozenset({"created_at"})


@dataclass(frozen=True)
class Progress:
    """What a progress file holds: the run header and the latest result per puzzle."""

    metadata: dict | None
    results: dict[str, dict]


@dataclass(frozen=True)
class FreshRun:
    metadata: dict


@dataclass(frozen=True)
class ResumedRun:
    metadata: dict
    finished: dict[str, dict]


@dataclass(frozen=True)
class Refusal:
    reason: str


def progress_path(report: Path) -> Path:
    """The progress file for a report: ``run.json`` -> ``run.partial.jsonl``."""
    return report.with_suffix(".partial.jsonl")


def _record(line: str) -> dict | None:
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    return record if isinstance(record, dict) else None


def parse_progress(lines: Iterable[str]) -> Progress:
    """Read progress lines, skipping any that are malformed or cut off by a crash."""
    metadata: dict | None = None
    results: dict[str, dict] = {}
    for line in lines:
        record = _record(line)
        if record is None:
            continue
        if record.get("kind") == "run" and isinstance(record.get("metadata"), dict):
            metadata = record["metadata"]
        result = record.get("result")
        if (record.get("kind") == "result" and isinstance(result, dict)
                and isinstance(result.get("puzzle_id"), str)):
            results[result["puzzle_id"]] = result
    return Progress(metadata, results)


def _mismatches(saved: Mapping, current: Mapping) -> list[str]:
    keys = (set(saved) | set(current)) - _RESUME_IGNORED
    return sorted(key for key in keys if saved.get(key) != current.get(key))


def plan_start(
    saved: Progress | None, metadata: dict, resume: bool, progress_file: Path
) -> FreshRun | ResumedRun | Refusal:
    """Decide how a run starts, given any saved progress and the ``--resume`` flag."""
    if saved is None or (saved.metadata is None and not saved.results):
        return FreshRun(metadata)
    if not resume:
        return Refusal(
            f"{progress_file} holds progress from an earlier run. Pass --resume to "
            "continue it, or delete the file to start over."
        )
    if saved.metadata is None:
        return Refusal(f"{progress_file} has no run header, so it cannot be resumed.")
    differing = _mismatches(saved.metadata, metadata)
    if differing:
        return Refusal(
            "--resume needs the same settings and code as the saved run. "
            f"These differ: {', '.join(differing)}."
        )
    finished = {
        puzzle_id: result for puzzle_id, result in saved.results.items()
        if result.get("status") in _FINISHED_STATUSES
    }
    return ResumedRun(saved.metadata, finished)


def error_result(puzzle_id: str, error: Exception) -> dict:
    """A puzzle result for a provider error, shaped like a normal result."""
    return {
        "puzzle_id": puzzle_id,
        "status": "error",
        "groups_solved": 0,
        "mistakes": 0,
        "turns": 0,
        "total_reward": 0.0,
        "guesses": [],
        "error": str(error),
    }


# --- file and process edges -------------------------------------------------


def read_progress(path: Path) -> Progress | None:
    if not path.exists():
        return None
    return parse_progress(path.read_text(encoding="utf-8").splitlines())


def start_progress(path: Path, metadata: Mapping) -> None:
    """Create the progress file with its run header, replacing any empty one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"kind": "run", "metadata": dict(metadata)}) + "\n",
                    encoding="utf-8")


def append_result(path: Path, result: Mapping) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"kind": "result", "result": dict(result)}) + "\n")


def read_git_commit(repo: Path) -> str:
    """The commit checked out in ``repo``, or ``"unknown"`` if git cannot say."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return completed.stdout.strip() or "unknown"
