"""The baseline evaluation report records whether the feedback rules were on."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from connections_rl.evaluate import main
from connections_rl.knowledge import WordNetKnowledgeCache


PUZZLE = {
    "puzzle_id": "toy",
    "groups": [
        {"title": "first", "color": "yellow", "words": ["A", "B", "C", "D"]},
        {"title": "second", "color": "green", "words": ["E", "F", "G", "H"]},
        {"title": "third", "color": "blue", "words": ["I", "J", "K", "L"]},
        {"title": "fourth", "color": "purple", "words": ["M", "N", "O", "P"]},
    ],
}


class EmptyWordNet:
    def lemmas(self, word, pos=None):
        return ()


@unittest.skipUnless(importlib.util.find_spec("nltk"), "NLTK is optional")
class EvaluateReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "toy.json").write_text(json.dumps(PUZZLE), encoding="utf-8")

    def run_report(self, *extra: str) -> dict:
        output = self.root / f"report{len(extra)}.json"
        with mock.patch.object(WordNetKnowledgeCache, "from_nltk",
                               lambda vectors: WordNetKnowledgeCache(EmptyWordNet(), vectors)), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--puzzles", str(self.root), "--output", str(output), *extra]), 0)
        return json.loads(output.read_text(encoding="utf-8"))

    def test_report_records_rules_on(self):
        report = self.run_report("--feedback-rules")

        self.assertIs(report["feedback_rules"], True)
        self.assertEqual(report["count"], 1)

    def test_report_records_rules_off_by_default(self):
        report = self.run_report()

        self.assertIs(report["feedback_rules"], False)


if __name__ == "__main__":
    unittest.main()
