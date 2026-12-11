"""The LLM run summarizer groups repeats and compares configurations."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_llm_runs import main, summarize

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def _report(model, wins, purple_solved, *, provider="deepseek", effort=None,
            cost=0.1, ids=("a", "b", "c", "d"), **extra) -> dict:
    count = len(ids)
    return {**extra,
        "agent": "llm", "provider": provider, "model": model, "effort": effort,
        "count": count, "wins": wins, "win_rate": wins / count,
        "mean_groups_solved": 2.5, "mean_reward": 1.0,
        "manifest_sha256": "abc",
        "estimated_cost_usd": cost,
        "fallback_guesses": 0,
        "solved_rate_by_color": {
            color: {"solved": solved, "of": count, "rate": solved / count}
            for color, solved in (
                ("yellow", count), ("green", count), ("blue", count),
                ("purple", purple_solved),
            )
        },
        "results": [
            {"puzzle_id": pid, "status": "won" if index < wins else "lost"}
            for index, pid in enumerate(ids)
        ],
    }


class SummarizeTests(unittest.TestCase):
    def _write(self, directory, name, report):
        path = Path(directory) / name
        path.write_text(json.dumps(report), encoding="utf-8")
        return path

    def test_repeats_of_one_config_are_averaged_with_spread(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = [
                self._write(tmp, "r1.json", _report("deepseek-chat", wins=2, purple_solved=1)),
                self._write(tmp, "r2.json", _report("deepseek-chat", wins=4, purple_solved=3)),
            ]
            result = summarize(paths)
            self.assertEqual(len(result["configurations"]), 1)
            row = result["configurations"][0]
            self.assertEqual(row["runs"], 2)
            self.assertEqual(row["wins"]["mean"], 3.0)
            self.assertEqual(row["wins"]["min"], 2)
            self.assertEqual(row["wins"]["max"], 4)
            self.assertGreater(row["wins"]["stdev"], 0.0)
            self.assertEqual(row["color_solve_rate"]["purple"]["mean"], 0.5)
            self.assertEqual(row["total_estimated_cost_usd"], 0.2)

    def test_win_consistency_counts_across_repeats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Run 1 wins a,b; run 2 wins a,b,c -> a,b every run; c some; d none.
            r1 = _report("deepseek-chat", wins=2, purple_solved=0)
            r2 = _report("deepseek-chat", wins=3, purple_solved=0)
            paths = [self._write(tmp, "r1.json", r1), self._write(tmp, "r2.json", r2)]
            consistency = summarize(paths)["configurations"][0]["win_consistency"]
            self.assertEqual(consistency["won_by_every_run"], 2)
            self.assertEqual(consistency["won_by_some_run"], 3)
            self.assertEqual(consistency["won_by_no_run"], 1)

    def test_distinct_configs_form_a_leaderboard_sorted_by_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = [
                self._write(tmp, "chat.json", _report("deepseek-chat", wins=2, purple_solved=1)),
                self._write(tmp, "reason.json",
                            _report("deepseek-reasoner", wins=4, purple_solved=2)),
            ]
            rows = summarize(paths)["configurations"]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["model"], "deepseek-reasoner")  # most wins first

    def test_mismatched_puzzle_sets_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = [
                self._write(tmp, "a.json", _report("deepseek-chat", 2, 1, ids=("a", "b", "c", "d"))),
                self._write(tmp, "b.json", _report("deepseek-chat", 2, 1, ids=("a", "b", "c", "e"))),
            ]
            with self.assertRaises(ValueError):
                summarize(paths)


class ConfigGroupingTests(unittest.TestCase):
    def _rows(self, *reports: dict) -> list[dict]:
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for index, report in enumerate(reports):
                path = Path(tmp) / f"r{index}.json"
                path.write_text(json.dumps(report), encoding="utf-8")
                paths.append(path)
            return summarize(paths)["configurations"]

    def test_hint_on_and_hint_off_give_two_rows(self) -> None:
        rows = self._rows(
            _report("deepseek-chat", 2, 1, one_away_hint=True),
            _report("deepseek-chat", 3, 1, one_away_hint=False),
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["one_away_hint"] for row in rows}, {True, False})

    def test_each_config_field_splits_rows(self) -> None:
        for field, first, second in (
            ("temperature", 0.0, 1.0),
            ("max_invalid_retries", 2, 3),
            ("prompt_sha256", "a" * 64, "b" * 64),
        ):
            with self.subTest(field=field):
                rows = self._rows(_report("deepseek-chat", 2, 1, **{field: first}),
                                  _report("deepseek-chat", 2, 1, **{field: second}))
                self.assertEqual(len(rows), 2)

    def test_a_missing_key_never_equals_the_default(self) -> None:
        rows = self._rows(
            _report("deepseek-chat", 2, 1),
            _report("deepseek-chat", 2, 1, one_away_hint=True, temperature=None),
        )
        self.assertEqual(len(rows), 2)

    def test_a_missing_key_never_equals_the_word_unknown(self) -> None:
        rows = self._rows(_report("deepseek-chat", 2, 1),
                          _report("deepseek-chat", 2, 1, prompt_sha256="unknown"))
        self.assertEqual(len(rows), 2)

    def test_a_missing_key_shows_as_unknown(self) -> None:
        row = self._rows(_report("deepseek-chat", 2, 1))[0]
        self.assertEqual(row["one_away_hint"], "unknown")
        self.assertEqual(row["prompt_sha256"], "unknown")

    def test_a_null_effort_stays_null(self) -> None:
        self.assertIsNone(self._rows(_report("deepseek-chat", 2, 1, effort=None))[0]["effort"])

    def test_repeats_of_one_full_config_merge(self) -> None:
        config = {"one_away_hint": True, "temperature": None, "max_invalid_retries": 2,
                  "prompt_sha256": "c" * 64}
        rows = self._rows(_report("deepseek-chat", 2, 1, **config),
                          _report("deepseek-chat", 4, 1, **config))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["runs"], 2)

    def test_errors_are_counted_per_config(self) -> None:
        rows = self._rows(_report("deepseek-chat", 2, 1, errors=1),
                          _report("deepseek-chat", 2, 1, errors=3))
        self.assertEqual(rows[0]["errors"]["mean"], 2.0)

    def test_reports_from_before_error_tracking_count_zero_errors(self) -> None:
        self.assertEqual(self._rows(_report("deepseek-chat", 2, 1))[0]["errors"]["mean"], 0)


class TableTests(unittest.TestCase):
    def test_the_table_shows_the_settings_that_split_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, hint in (("on.json", True), ("off.json", False)):
                path = Path(tmp) / name
                report = _report("deepseek-chat", 2, 1, one_away_hint=hint,
                                 prompt_sha256="0123456789abcdef" * 4, errors=1)
                path.write_text(json.dumps(report), encoding="utf-8")
                paths.append(str(path))
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                main([*paths, "--output", str(Path(tmp) / "summary.json")])
        rows = printed.getvalue().splitlines()[2:4]
        self.assertEqual(sorted(row.split()[3] for row in rows), ["off", "on"])
        for row in rows:
            self.assertIn("01234567", row)
        self.assertIn("errors", printed.getvalue().splitlines()[0])


class ExistingReportTests(unittest.TestCase):
    """Summarize copies of the committed reports; the originals are never written."""

    def _summarize_copies(self, names: list[str]) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            copies = [Path(shutil.copy(REPORTS / name, tmp)) for name in names]
            return summarize(copies)

    def test_the_three_deepseek_repeats_still_merge_into_51_38_48(self) -> None:
        names = [f"deepseek_chat_val_{index}.json" for index in (1, 2, 3)]
        rows = self._summarize_copies(names)["configurations"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["runs"], 3)
        self.assertEqual(rows[0]["wins"]["min"], 38)
        self.assertEqual(rows[0]["wins"]["max"], 51)
        self.assertAlmostEqual(rows[0]["wins"]["mean"], 137 / 3)
        self.assertEqual(round(rows[0]["wins"]["mean"], 1), 45.7)

    def test_hint_off_and_hint_on_v2_no_longer_merge(self) -> None:
        rows = self._summarize_copies(["ab_hint_off.json", "ab_hint_on_v2.json"])
        self.assertEqual(len(rows["configurations"]), 2)


if __name__ == "__main__":
    unittest.main()
