"""Wrong-guess feedback rules out guesses that cannot be an unsolved group."""

import json
import random
import unittest
from pathlib import Path

from connections_rl.environment import ConnectionsEnv, GuessRecord
from connections_rl.feedback_rules import still_possible
from connections_rl.puzzle import load_puzzle


REPO_ROOT = Path(__file__).resolve().parent.parent

INCORRECT = GuessRecord(("A", "B", "C", "D"), "incorrect")
ONE_AWAY = GuessRecord(("A", "B", "C", "D"), "one_away")


class IncorrectFeedbackTests(unittest.TestCase):
    def test_rules_out_a_candidate_sharing_three_words(self):
        self.assertEqual(still_possible([("A", "B", "C", "E"), ("E", "F", "G", "H")],
                                        (INCORRECT,)), (False, True))

    def test_rules_out_a_candidate_sharing_all_four_words(self):
        self.assertEqual(still_possible([("A", "B", "C", "D"), ("E", "F", "G", "H")],
                                        (INCORRECT,)), (False, True))

    def test_keeps_candidates_sharing_two_one_or_zero_words(self):
        candidates = [("A", "B", "E", "F"), ("A", "E", "F", "G"), ("E", "F", "G", "H")]

        self.assertEqual(still_possible(candidates, (INCORRECT,)), (True, True, True))


class OneAwayFeedbackTests(unittest.TestCase):
    def test_rules_out_a_candidate_sharing_exactly_two_words(self):
        self.assertEqual(still_possible([("A", "B", "E", "F"), ("E", "F", "G", "H")],
                                        (ONE_AWAY,)), (False, True))

    def test_keeps_candidates_sharing_three_one_or_zero_words(self):
        candidates = [("A", "B", "C", "E"), ("A", "E", "F", "G"), ("E", "F", "G", "H")]

        self.assertEqual(still_possible(candidates, (ONE_AWAY,)), (True, True, True))


class HistoryTests(unittest.TestCase):
    def test_empty_history_keeps_every_candidate(self):
        candidates = [("A", "B", "C", "D"), ("A", "B", "E", "F"), ("E", "F", "G", "H")]

        self.assertEqual(still_possible(candidates, ()), (True, True, True))

    def test_no_candidates_gives_an_empty_result(self):
        self.assertEqual(still_possible([], (INCORRECT, ONE_AWAY)), ())

    def test_one_candidate_that_survives_is_kept(self):
        self.assertEqual(still_possible([("E", "F", "G", "H")], (INCORRECT,)), (True,))

    def test_a_candidate_must_pass_every_rule_in_the_history(self):
        history = (
            GuessRecord(("A", "B", "C", "D"), "incorrect"),
            GuessRecord(("E", "F", "G", "H"), "one_away"),
        )
        candidates = [
            ("A", "B", "C", "I"),  # three words from the incorrect guess
            ("E", "F", "I", "J"),  # two words from the one-away guess
            ("A", "B", "E", "I"),  # passes both rules
            ("E", "F", "G", "I"),  # passes both rules
        ]

        self.assertEqual(still_possible(candidates, history), (False, False, True, True))

    def test_correct_guess_imposes_no_rule(self):
        correct = GuessRecord(("A", "B", "C", "D"), "correct")
        candidates = [("A", "B", "C", "E"), ("A", "B", "E", "F")]

        self.assertEqual(still_possible(candidates, (correct,)), (True, True))

    def test_word_order_inside_a_candidate_does_not_matter(self):
        candidates = [("C", "E", "A", "B"), ("F", "B", "E", "A")]

        self.assertEqual(still_possible(candidates, (INCORRECT,)), (False, True))
        self.assertEqual(still_possible(candidates, (ONE_AWAY,)), (True, False))

    def test_word_order_inside_a_past_guess_does_not_matter(self):
        shuffled = GuessRecord(("D", "B", "A", "C"), "incorrect")

        self.assertEqual(still_possible([("A", "B", "C", "E"), ("A", "B", "E", "F")],
                                        (shuffled,)), (False, True))

    def test_result_follows_the_candidate_order(self):
        candidates = [("E", "F", "G", "H"), ("A", "B", "C", "E"), ("E", "F", "G", "I")]

        self.assertEqual(still_possible(candidates, (INCORRECT,)), (True, False, True))

    def test_history_that_rules_out_every_candidate_raises_value_error(self):
        history = (
            GuessRecord(("A", "B", "C", "D"), "incorrect"),
            GuessRecord(("A", "B", "C", "E"), "incorrect"),
        )

        with self.assertRaisesRegex(ValueError, "rules out every candidate"):
            still_possible([("A", "B", "C", "F"), ("A", "B", "D", "E")], history)


class RealFeedbackTests(unittest.TestCase):
    """Real environment feedback never rules out an unsolved true group."""

    def test_unsolved_groups_stay_possible_in_random_train_games(self):
        split = json.loads((REPO_ROOT / "data/splits/nyt-v1.json").read_text(encoding="utf-8"))
        train_ids = split["splits"]["train"][::8]
        feedback_seen = set()
        for puzzle_index, puzzle_id in enumerate(train_ids):
            puzzle = load_puzzle(REPO_ROOT / f"data/puzzles/nyt/{puzzle_id}.json")
            for game_seed in (1, 2, 3):
                rng = random.Random(1000 * puzzle_index + game_seed)
                env = ConnectionsEnv(puzzle)
                observation = env.reset(seed=game_seed)
                while observation.status == "in_progress":
                    candidates = env.available_guesses()
                    possible = still_possible(candidates, observation.guess_history)
                    kept = {frozenset(words) for words, keep in zip(candidates, possible) if keep}
                    with self.subTest(puzzle=puzzle_id, seed=game_seed,
                                      turn=len(observation.guess_history)):
                        self.assertTrue(kept)
                        for group in puzzle.groups:
                            if group not in observation.solved_groups:
                                self.assertIn(frozenset(group.words), kept)
                    guess = _random_legal_guess(rng, puzzle, observation, candidates, kept)
                    observation = env.step(guess).observation
                    feedback_seen.add(observation.guess_history[-1].feedback)
        self.assertEqual(feedback_seen, {"correct", "one_away", "incorrect"})


def _random_legal_guess(rng, puzzle, observation, candidates, kept):
    """Mix plain random guesses with rule-respecting ones and some true groups."""
    roll = rng.random()
    if roll < 0.15:
        unsolved = [group for group in puzzle.groups if group not in observation.solved_groups]
        return rng.choice(unsolved).words
    if roll < 0.55:
        return rng.choice([words for words in candidates if frozenset(words) in kept])
    return rng.choice(candidates)


if __name__ == "__main__":
    unittest.main()
