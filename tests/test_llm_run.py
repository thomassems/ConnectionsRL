"""Crash-safe LLM runs: metadata, a progress file, provider errors and --resume.

Every run here uses a fake chat model and fixture puzzles in a temporary
folder. Nothing calls a real provider or reads the held-out test split.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import NoReturn
from unittest import mock

from connections_rl import llm_solver
from connections_rl.llm_run import (
    FreshRun,
    Progress,
    Refusal,
    ResumedRun,
    error_result,
    parse_progress,
    plan_start,
    progress_path,
    read_git_commit,
)
from connections_rl.llm_solver import (
    Completion,
    ProviderError,
    build_parser,
    run_from_args,
)
from connections_rl.puzzle import load_puzzle

EXAMPLE = Path(__file__).resolve().parent.parent / "data/puzzles/example.json"
PUZZLE_IDS = ("fx-1", "fx-2", "fx-3", "fx-4")
CREATED_AT = "2026-12-10T12:00:00+00:00"
METADATA_KEYS = (
    "prompt_sha256", "created_at", "git_commit", "max_tokens", "max_invalid_retries",
    "temperature", "seed", "one_away_hint", "provider", "model", "effort",
)


class Refused(Exception):
    """Raised by the test ``fail`` callback in place of argparse's exit."""


def _fail(message: str) -> NoReturn:
    raise Refused(message)


class PerfectChat:
    """Solve the example groups; count how many puzzles it was asked to start."""

    def __init__(self) -> None:
        self._groups = [list(group.words) for group in load_puzzle(EXAMPLE).groups]
        self.puzzles_started = 0

    def complete(self, system: str, messages: list[dict]) -> Completion:
        prompt = messages[-1]["content"]
        if "No guesses yet." in prompt and len(messages) == 1:
            self.puzzles_started += 1
            self.before_puzzle(self.puzzles_started)
        remaining = {word.strip() for word in prompt.splitlines()[0].split(":", 1)[1].split(",")}
        for words in self._groups:
            if set(words).issubset(remaining):
                return Completion(json.dumps({"words": words}), 20, 8, "end_turn")
        return Completion("{}", 20, 8, "end_turn")

    def before_puzzle(self, number: int) -> None:
        """Hook for fakes that fail on a given puzzle."""


class ProviderErrorOnPuzzle(PerfectChat):
    def __init__(self, failing: int) -> None:
        super().__init__()
        self._failing = failing

    def before_puzzle(self, number: int) -> None:
        if number == self._failing:
            raise ProviderError("APITimeoutError")


class CrashOnPuzzle(PerfectChat):
    def __init__(self, failing: int) -> None:
        super().__init__()
        self._failing = failing

    def before_puzzle(self, number: int) -> None:
        if number == self._failing:
            raise RuntimeError("process killed")


class RunFixture(unittest.TestCase):
    """Write four copies of the example puzzle and a split that lists them."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        puzzles = root / "puzzles"
        puzzles.mkdir()
        example = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        for puzzle_id in PUZZLE_IDS:
            (puzzles / f"{puzzle_id}.json").write_text(
                json.dumps({**example, "puzzle_id": puzzle_id}), encoding="utf-8"
            )
        split = root / "split.json"
        split.write_text(json.dumps({"splits": {"validation": list(PUZZLE_IDS)}}),
                         encoding="utf-8")
        self.output = root / "out" / "report.json"
        self.base_argv = ["--puzzles", str(puzzles), "--split", str(split),
                          "--output", str(self.output)]

    def run_cli(self, chat, *extra: str, git_commit: str = "abc123") -> int:
        args = build_parser().parse_args([*self.base_argv, *extra])
        with contextlib.redirect_stdout(io.StringIO()):
            return run_from_args(args, chat, git_commit=git_commit,
                                 created_at=CREATED_AT, fail=_fail)

    def report(self) -> dict:
        return json.loads(self.output.read_text(encoding="utf-8"))

    def progress_lines(self) -> list[dict]:
        text = progress_path(self.output).read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]

    def progress_ids(self) -> list[tuple[str, str]]:
        return [(line["result"]["puzzle_id"], line["result"]["status"])
                for line in self.progress_lines() if line["kind"] == "result"]


class RunReportTests(RunFixture):
    def test_a_report_has_every_metadata_key(self) -> None:
        self.run_cli(PerfectChat(), "--seed", "9", "--temperature", "0.5",
                     "--max-tokens", "512", "--max-invalid-retries", "1",
                     "--no-one-away-hint")
        report = self.report()
        for key in METADATA_KEYS:
            self.assertIn(key, report)
        self.assertEqual(report["created_at"], CREATED_AT)
        self.assertEqual(report["git_commit"], "abc123")
        self.assertEqual(report["prompt_sha256"], llm_solver.prompt_sha256())
        self.assertEqual(
            {key: report[key] for key in ("seed", "temperature", "max_tokens",
                                          "max_invalid_retries", "one_away_hint")},
            {"seed": 9, "temperature": 0.5, "max_tokens": 512,
             "max_invalid_retries": 1, "one_away_hint": False},
        )
        self.assertEqual((report["provider"], report["model"], report["effort"]),
                         ("deepseek", "deepseek-chat", None))

    def test_prompt_sha256_in_the_report_changes_when_the_prompt_changes(self) -> None:
        self.run_cli(PerfectChat())
        first = self.report()["prompt_sha256"]
        progress_path(self.output).unlink()
        with mock.patch.object(llm_solver, "SYSTEM_PROMPT", "A different prompt."):
            self.run_cli(PerfectChat())
        self.assertNotEqual(self.report()["prompt_sha256"], first)

    def test_a_clean_run_wins_every_puzzle_and_logs_each_one(self) -> None:
        self.run_cli(PerfectChat())
        self.assertEqual(self.report()["wins"], 4)
        self.assertEqual(self.progress_ids(), [(pid, "won") for pid in PUZZLE_IDS])
        self.assertEqual(self.progress_lines()[0]["kind"], "run")

    def test_token_totals_add_up_the_puzzles(self) -> None:
        self.run_cli(PerfectChat())
        report = self.report()
        self.assertEqual(report["input_tokens"], 4 * 4 * 20)
        self.assertEqual(report["output_tokens"], 4 * 4 * 8)
        self.assertEqual([r["input_tokens"] for r in report["results"]], [80] * 4)


class ProviderErrorTests(RunFixture):
    def test_an_error_on_puzzle_3_keeps_puzzles_1_and_2_and_records_puzzle_3(self) -> None:
        self.run_cli(ProviderErrorOnPuzzle(3))
        self.assertEqual(
            self.progress_ids(),
            [("fx-1", "won"), ("fx-2", "won"), ("fx-3", "error"), ("fx-4", "won")],
        )
        error = self.report()["results"][2]
        self.assertEqual((error["puzzle_id"], error["status"], error["error"]),
                         ("fx-3", "error", "APITimeoutError"))

    def test_the_error_count_shows_in_the_summary(self) -> None:
        self.run_cli(ProviderErrorOnPuzzle(3))
        report = self.report()
        self.assertEqual(report["errors"], 1)
        self.assertEqual(report["count"], 4)
        self.assertEqual(report["wins"], 3)

    def test_a_crash_keeps_the_finished_puzzles_in_the_progress_file(self) -> None:
        with self.assertRaises(RuntimeError):
            self.run_cli(CrashOnPuzzle(3))
        self.assertEqual(self.progress_ids(), [("fx-1", "won"), ("fx-2", "won")])
        self.assertFalse(self.output.exists())


class ResumeTests(RunFixture):
    def test_resume_skips_finished_puzzles_and_finishes_the_rest(self) -> None:
        with self.assertRaises(RuntimeError):
            self.run_cli(CrashOnPuzzle(3))
        chat = PerfectChat()
        self.run_cli(chat, "--resume")
        self.assertEqual(chat.puzzles_started, 2)
        report = self.report()
        self.assertEqual([r["puzzle_id"] for r in report["results"]], list(PUZZLE_IDS))
        self.assertEqual(report["wins"], 4)

    def test_resume_replays_a_puzzle_that_errored(self) -> None:
        self.run_cli(ProviderErrorOnPuzzle(3))
        chat = PerfectChat()
        self.run_cli(chat, "--resume")
        self.assertEqual(chat.puzzles_started, 1)
        self.assertEqual(self.report()["errors"], 0)
        self.assertEqual(self.report()["wins"], 4)

    def test_resume_keeps_the_token_counts_of_finished_puzzles(self) -> None:
        with self.assertRaises(RuntimeError):
            self.run_cli(CrashOnPuzzle(3))
        self.run_cli(PerfectChat(), "--resume")
        self.assertEqual(self.report()["input_tokens"], 4 * 80)

    def test_resume_refuses_a_run_with_different_settings(self) -> None:
        with self.assertRaises(RuntimeError):
            self.run_cli(CrashOnPuzzle(3), "--seed", "7")
        with self.assertRaises(Refused) as caught:
            self.run_cli(PerfectChat(), "--resume", "--seed", "8")
        self.assertIn("seed", str(caught.exception))

    def test_resume_refuses_a_run_from_a_different_commit(self) -> None:
        with self.assertRaises(RuntimeError):
            self.run_cli(CrashOnPuzzle(3))
        with self.assertRaises(Refused) as caught:
            self.run_cli(PerfectChat(), "--resume", git_commit="def456")
        self.assertIn("git_commit", str(caught.exception))

    def test_a_new_run_refuses_to_overwrite_saved_progress(self) -> None:
        with self.assertRaises(RuntimeError):
            self.run_cli(CrashOnPuzzle(3))
        before = progress_path(self.output).read_text(encoding="utf-8")
        with self.assertRaises(Refused) as caught:
            self.run_cli(PerfectChat())
        self.assertIn("--resume", str(caught.exception))
        self.assertEqual(progress_path(self.output).read_text(encoding="utf-8"), before)

    def test_resume_without_saved_progress_starts_a_fresh_run(self) -> None:
        self.run_cli(PerfectChat(), "--resume")
        self.assertEqual(self.report()["wins"], 4)


class ProgressFileTests(unittest.TestCase):
    def test_the_progress_file_sits_next_to_the_report(self) -> None:
        self.assertEqual(progress_path(Path("reports/run.json")),
                         Path("reports/run.partial.jsonl"))

    def test_parse_reads_the_header_and_the_results(self) -> None:
        lines = [
            json.dumps({"kind": "run", "metadata": {"seed": 7}}),
            json.dumps({"kind": "result", "result": {"puzzle_id": "a", "status": "won"}}),
        ]
        self.assertEqual(
            parse_progress(lines),
            Progress({"seed": 7}, {"a": {"puzzle_id": "a", "status": "won"}}),
        )

    def test_a_later_result_for_the_same_puzzle_wins(self) -> None:
        lines = [
            json.dumps({"kind": "result", "result": {"puzzle_id": "a", "status": "error"}}),
            json.dumps({"kind": "result", "result": {"puzzle_id": "a", "status": "won"}}),
        ]
        self.assertEqual(parse_progress(lines).results["a"]["status"], "won")

    def test_a_truncated_last_line_is_ignored(self) -> None:
        lines = [
            json.dumps({"kind": "result", "result": {"puzzle_id": "a", "status": "won"}}),
            '{"kind": "result", "result": {"puzzle_id": "b", "sta',
        ]
        self.assertEqual(set(parse_progress(lines).results), {"a"})

    def test_malformed_records_are_ignored(self) -> None:
        lines = ["[]", "7", json.dumps({"kind": "result", "result": {"status": "won"}}),
                 json.dumps({"kind": "result", "result": {"puzzle_id": 3, "status": "won"}}),
                 json.dumps({"kind": "run", "metadata": "not a dict"}), ""]
        self.assertEqual(parse_progress(lines), Progress(None, {}))


PLAN_METADATA = {"seed": 7, "model": "m", "created_at": "2026-12-01T00:00:00+00:00"}


class PlanStartTests(unittest.TestCase):
    METADATA = PLAN_METADATA
    LOG = Path("out/report.partial.jsonl")

    def test_no_saved_progress_starts_fresh(self) -> None:
        self.assertEqual(plan_start(None, self.METADATA, False, self.LOG),
                         FreshRun(self.METADATA))

    def test_an_empty_progress_file_starts_fresh(self) -> None:
        self.assertEqual(plan_start(Progress(None, {}), self.METADATA, False, self.LOG),
                         FreshRun(self.METADATA))

    def test_saved_progress_without_resume_is_refused(self) -> None:
        saved = Progress(self.METADATA, {})
        start = plan_start(saved, self.METADATA, False, self.LOG)
        self.assertIsInstance(start, Refusal)

    def test_resume_keeps_the_saved_start_time_and_finished_puzzles(self) -> None:
        won = {"puzzle_id": "a", "status": "won"}
        errored = {"puzzle_id": "b", "status": "error"}
        saved = Progress(self.METADATA, {"a": won, "b": errored})
        current = {**self.METADATA, "created_at": "2026-12-10T00:00:00+00:00"}
        self.assertEqual(plan_start(saved, current, True, self.LOG),
                         ResumedRun(self.METADATA, {"a": won}))

    def test_resume_names_every_setting_that_differs(self) -> None:
        saved = Progress(self.METADATA, {})
        current = {**self.METADATA, "seed": 8, "model": "other"}
        start = plan_start(saved, current, True, self.LOG)
        assert isinstance(start, Refusal)
        self.assertIn("model, seed", start.reason)

    def test_resume_without_a_run_header_is_refused(self) -> None:
        saved = Progress(None, {"a": {"puzzle_id": "a", "status": "won"}})
        self.assertIsInstance(plan_start(saved, self.METADATA, True, self.LOG), Refusal)


class ErrorResultTests(unittest.TestCase):
    def test_an_error_result_has_the_shape_of_a_puzzle_result(self) -> None:
        self.assertEqual(
            error_result("fx-3", ProviderError("APITimeoutError")),
            {"puzzle_id": "fx-3", "status": "error", "groups_solved": 0, "mistakes": 0,
             "turns": 0, "total_reward": 0.0, "guesses": [], "error": "APITimeoutError"},
        )


class GitCommitTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("git"), "needs the git program")
    def test_reads_the_commit_checked_out_in_a_repository(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            git = ["git", "-C", tmp, "-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "start"], check=True)
            expected = subprocess.run([*git, "rev-parse", "HEAD"], check=True,
                                      capture_output=True, text=True).stdout.strip()
            self.assertEqual(read_git_commit(Path(tmp)), expected)

    def test_a_folder_outside_any_repository_gives_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(read_git_commit(Path(tmp)), "unknown")

    def test_a_missing_git_program_gives_unknown(self) -> None:
        with mock.patch("subprocess.run", side_effect=FileNotFoundError("git")):
            self.assertEqual(read_git_commit(Path(".")), "unknown")


if __name__ == "__main__":
    unittest.main()
