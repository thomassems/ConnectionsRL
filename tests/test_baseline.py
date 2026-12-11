"""The runnable baseline uses game feedback without seeing the answer key."""

import unittest

from connections_rl import (
    ClueBatch, ClueEvidence, ConnectionsEnv, Group, GuessRecord, Observation, Puzzle,
)
from connections_rl.baseline import ClueBaseline


class EmptyMeanings:
    def find(self, words):
        return ClueBatch("meaning", (True,) * 4, ())

    def find_after_edits(self, words, forms, relation):
        return ClueBatch("meaning", (False,) * 4, ())


class EmptyForms:
    def find(self, words):
        return ClueBatch("word_form", (True,) * 4, ())


class TableMeanings(EmptyMeanings):
    """Give a fixed meaning strength to a few groups and nothing to the rest."""

    def __init__(self, strengths):
        self._strengths = {frozenset(words): value for words, value in strengths.items()}

    def find(self, words):
        value = self._strengths.get(frozenset(words), 0.0)
        evidence = (
            (ClueEvidence("meaning", "shared_synset", value, value, (), "table"),)
            if value else ()
        )
        return ClueBatch("meaning", (True,) * 4, evidence)


# ABCE earns a one-away. ABFG shares exactly two of its words, so the
# feedback rules forbid it; without them the baseline still tries it.
TOY_PUZZLE = Puzzle("toy", (
    Group("first", "yellow", ("A", "B", "C", "D")),
    Group("second", "green", ("E", "F", "G", "H")),
    Group("third", "blue", ("I", "J", "K", "L")),
    Group("fourth", "purple", ("M", "N", "O", "P")),
))
TOY_STRENGTHS = {"ABCE": 0.9, "ABFG": 0.8, "ABCD": 0.7}


def play_toy_puzzle(baseline):
    """Return each chosen guess as sorted letters, with the history before it."""
    env = ConnectionsEnv(TOY_PUZZLE)
    observation = env.reset(seed=7)
    choices = []
    while observation.status == "in_progress":
        choice = baseline.rank(observation, env.available_guesses())[0].words
        choices.append(("".join(sorted(choice)), observation.guess_history))
        observation = env.step(choice).observation
    return choices


def allowed_by_feedback(words, history):
    """Check a guess against the two feedback rules, written out independently."""
    for record in history:
        shared = len(set(words).intersection(record.words))
        if record.feedback == "incorrect" and shared >= 3:
            return False
        if record.feedback == "one_away" and shared == 2:
            return False
    return True


class BaselineTests(unittest.TestCase):
    def test_incorrect_feedback_rules_out_three_word_overlap(self):
        baseline = ClueBaseline(EmptyMeanings(), EmptyForms())
        wrong = GuessRecord(("A", "B", "C", "D"), "incorrect")
        observation = Observation(
            ("A", "B", "C", "D", "E", "F", "G", "H"),
            (), 3, (wrong,), "in_progress",
        )
        impossible = ("A", "B", "C", "E")
        possible = ("E", "F", "G", "H")

        ranked = baseline.rank(observation, (impossible, possible))

        self.assertEqual(tuple(item.words for item in ranked), (possible,))

    def test_one_away_feedback_gives_a_small_hint(self):
        baseline = ClueBaseline(EmptyMeanings(), EmptyForms())
        candidate = ("A", "B", "C", "E")
        history = (GuessRecord(("A", "B", "C", "D"), "one_away"),)

        self.assertEqual(baseline.score(candidate, history).value, 0.05)
        self.assertEqual(baseline.score(candidate).value, 0.0)


class FeedbackRulesSwitchTests(unittest.TestCase):
    def test_rules_off_by_default_keeps_the_original_choices_on_a_fixed_puzzle(self):
        baseline = ClueBaseline(TableMeanings(TOY_STRENGTHS), EmptyForms())

        choices = [words for words, _ in play_toy_puzzle(baseline)]

        self.assertEqual(choices, ["ABCE", "ABFG", "ABCD", "EFGH", "IJKL", "MNOP"])

    def test_rules_off_switch_matches_the_default(self):
        default = ClueBaseline(TableMeanings(TOY_STRENGTHS), EmptyForms())
        off = ClueBaseline(TableMeanings(TOY_STRENGTHS), EmptyForms(), feedback_rules=False)

        self.assertEqual(play_toy_puzzle(off), play_toy_puzzle(default))

    def test_rules_on_never_pick_a_candidate_the_feedback_ruled_out(self):
        baseline = ClueBaseline(TableMeanings(TOY_STRENGTHS), EmptyForms(), feedback_rules=True)

        choices = play_toy_puzzle(baseline)

        for words, history in choices:
            self.assertTrue(allowed_by_feedback(words, history), words)
        self.assertEqual([words for words, _ in choices],
                         ["ABCE", "ABCD", "EFGH", "IJKL", "MNOP"])

    def test_rules_on_drop_candidates_sharing_two_words_with_a_one_away_guess(self):
        baseline = ClueBaseline(EmptyMeanings(), EmptyForms(), feedback_rules=True)
        observation = Observation(
            ("A", "B", "C", "D", "E", "F", "G", "H"),
            (), 3, (GuessRecord(("A", "B", "C", "D"), "one_away"),), "in_progress",
        )
        two_shared = ("A", "B", "E", "F")
        three_shared = ("A", "B", "C", "E")

        ranked = baseline.rank(observation, (two_shared, three_shared))

        self.assertEqual(tuple(item.words for item in ranked), (three_shared,))

    def test_rules_off_keep_candidates_sharing_two_words_with_a_one_away_guess(self):
        baseline = ClueBaseline(EmptyMeanings(), EmptyForms())
        observation = Observation(
            ("A", "B", "C", "D", "E", "F", "G", "H"),
            (), 3, (GuessRecord(("A", "B", "C", "D"), "one_away"),), "in_progress",
        )
        two_shared = ("A", "B", "E", "F")

        ranked = baseline.rank(observation, (two_shared,))

        self.assertEqual(tuple(item.words for item in ranked), (two_shared,))

    def test_rules_on_still_rule_out_three_word_overlap_with_an_incorrect_guess(self):
        baseline = ClueBaseline(EmptyMeanings(), EmptyForms(), feedback_rules=True)
        observation = Observation(
            ("A", "B", "C", "D", "E", "F", "G", "H"),
            (), 3, (GuessRecord(("A", "B", "C", "D"), "incorrect"),), "in_progress",
        )
        impossible = ("A", "B", "C", "E")
        possible = ("E", "F", "G", "H")

        ranked = baseline.rank(observation, (impossible, possible))

        self.assertEqual(tuple(item.words for item in ranked), (possible,))

    def test_rank_with_no_legal_guesses_returns_nothing(self):
        for feedback_rules in (False, True):
            baseline = ClueBaseline(EmptyMeanings(), EmptyForms(), feedback_rules=feedback_rules)
            observation = Observation(
                ("A", "B", "C", "D"), (), 3,
                (GuessRecord(("A", "B", "C", "D"), "incorrect"),), "in_progress",
            )
            with self.subTest(feedback_rules=feedback_rules):
                self.assertEqual(baseline.rank(observation, ()), ())


if __name__ == "__main__":
    unittest.main()
