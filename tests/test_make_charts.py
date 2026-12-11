"""The README charts read the saved reports and keep the earlier numbers."""

import tempfile
import unittest
from pathlib import Path
from statistics import mean
from unittest import mock

from scripts import make_charts


# Rates behind the published charts before the feedback-rules result was added.
OLD_RATES_BY_COLOR = {
    "baseline": (0.191489362, 0.269503546, 0.120567376, 0.070921986),
    "vectors": (0.262411348, 0.304964539, 0.156028369, 0.092198582),
    "network": (0.460992908, 0.399527187, 0.224586288, 0.153664303),
    "llm": (0.713947991, 0.548463357, 0.408983452, 0.347517730),
}


class GatherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_charts.gather()

    def test_reads_network_wins_with_feedback_rules_from_the_new_reports(self):
        self.assertEqual(self.data["network_feedback_rules_wins"], [27, 24, 32])

    def test_reads_network_color_rates_with_feedback_rules(self):
        rates = self.data["by_color"]["network_feedback_rules"]

        self.assertEqual(set(rates), set(make_charts.COLORS))
        self.assertTrue(all(0 < rate < 1 for rate in rates.values()))

    def test_old_wins_are_unchanged(self):
        self.assertEqual(self.data["wordnet"]["wins"], 6)
        self.assertEqual(self.data["vectors"]["wins"], 10)
        self.assertEqual(self.data["network_wins"], [16, 22, 19])
        self.assertEqual(self.data["llm_wins"], [51, 38, 48])

    def test_old_color_rates_are_unchanged(self):
        for series, expected in OLD_RATES_BY_COLOR.items():
            for color, rate in zip(make_charts.COLORS, expected):
                with self.subTest(series=series, color=color):
                    self.assertAlmostEqual(self.data["by_color"][series][color], rate, places=8)

    def test_rl_pass_means_are_unchanged(self):
        seeds = self.data["repeated"]["seeds"]
        means = [mean(seed["stages"][index]["wins"] for seed in seeds) for index in range(4)]

        self.assertEqual([round(value, 1) for value in means], [14.3, 18.7, 21.0, 21.0])


class GatherGuardTests(unittest.TestCase):
    def assert_gather_rejects(self, report_name, **changes):
        real_load = make_charts.load

        def load_changed(name):
            report = real_load(name)
            return {**report, **changes} if name == report_name else report

        with mock.patch.object(make_charts, "load", load_changed):
            with self.assertRaises(SystemExit):
                make_charts.gather()

    def test_rejects_a_network_report_made_without_the_feedback_rules(self):
        self.assert_gather_rejects("network_feedback_rules_seed7_rl.json", feedback_rules=False)

    def test_rejects_a_network_report_from_another_seed(self):
        self.assert_gather_rejects("network_feedback_rules_seed17_rl.json", seed=27)

    def test_rejects_a_supervised_checkpoint_in_place_of_the_trained_network(self):
        self.assert_gather_rejects("network_feedback_rules_seed27_rl.json",
                                   checkpoint=".venv/checkpoints/candidate_q_seed27.supervised.pt")


class WinsChartTests(unittest.TestCase):
    def test_shows_old_results_and_the_feedback_rules_result(self):
        data = make_charts.gather()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wins.svg"
            make_charts.chart_wins(data, path)
            text = path.read_text(encoding="utf-8")

        for label in (">6<", ">10<", "19.0  (16–22)", "45.7  (38–51)",
                      "27.7  (24–32)", "+ feedback rules"):
            with self.subTest(label=label):
                self.assertTrue(label in text, f"{label!r} is missing from the wins chart")


if __name__ == "__main__":
    unittest.main()
