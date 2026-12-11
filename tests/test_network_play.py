"""The network can play with the feedback rules; training play never uses them."""

import contextlib
import gzip
import hashlib
import importlib.util
import io
import json
import random
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest import mock

HAS_TRAINING_DEPS = bool(importlib.util.find_spec("numpy") and importlib.util.find_spec("torch"))
if HAS_TRAINING_DEPS:
    import numpy as np
    import torch

from connections_rl.environment import ConnectionsEnv, GuessRecord, Observation
from connections_rl.knowledge import WordNetKnowledgeCache
from connections_rl.puzzle import Group, Puzzle


WORDS = tuple("ABCDEFGHIJKLMNOP")
TOY_PUZZLE = Puzzle("toy", (
    Group("first", "yellow", ("A", "B", "C", "D")),
    Group("second", "green", ("E", "F", "G", "H")),
    Group("third", "blue", ("I", "J", "K", "L")),
    Group("fourth", "purple", ("M", "N", "O", "P")),
))
# ABCE earns a one-away, so ABFG (two shared words) is ruled out. ABEF is
# allowed but wrong, which then rules out ABEG (three shared words). Without
# the rules the network spends all four mistakes on these.
TOY_SCORES = {"ABCE": 0.9, "ABFG": 0.8, "ABEF": 0.7, "ABEG": 0.65, "ABCD": 0.6}


def write_puzzle(directory: Path, puzzle: Puzzle = TOY_PUZZLE) -> Path:
    path = directory / f"{puzzle.puzzle_id}.json"
    path.write_text(json.dumps({
        "puzzle_id": puzzle.puzzle_id,
        "groups": [
            {"title": group.title, "color": group.color, "words": list(group.words)}
            for group in puzzle.groups
        ],
    }), encoding="utf-8")
    return path


def toy_features(seed: int | None = None):
    from connections_rl.network import CLUE_DIM, VECTOR_DIM, PuzzleFeatures

    rng = np.random.default_rng(seed)
    vectors = (rng.normal(size=(16, VECTOR_DIM)) if seed is not None
               else np.zeros((16, VECTOR_DIM))).astype(np.float32)
    candidates = np.asarray(list(combinations(range(16), 4)), dtype=np.int16)
    return PuzzleFeatures(WORDS, vectors, candidates,
                          np.zeros((len(candidates), CLUE_DIM), dtype=np.float32))


class NoVectors:
    def vector(self, word):
        return None


class TableModel:
    """Score each candidate from a fixed table so the greedy choice is known."""

    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = {frozenset(WORDS.index(word) for word in key): value
                        for key, value in scores.items()}

    def eval(self):
        return self

    def __call__(self, word_vectors, candidate_ids, clues, state, overlaps):
        return torch.tensor([self._scores.get(frozenset(row.tolist()), 0.0)
                             for row in candidate_ids])


def allowed_by_feedback(words, history) -> bool:
    """Check a guess against the two feedback rules, written out independently."""
    for record in history:
        shared = len(set(words).intersection(record.words))
        if record.feedback == "incorrect" and shared >= 3:
            return False
        if record.feedback == "one_away" and shared == 2:
            return False
    return True


def guessed_letters(transitions, features) -> list[str]:
    return ["".join(sorted(features.guess(item.action))) for item in transitions]


@unittest.skipUnless(HAS_TRAINING_DEPS, "training dependencies are optional")
class PossibleIndicesTests(unittest.TestCase):
    def test_drop_legal_guesses_the_feedback_ruled_out(self):
        features = toy_features()
        observation = Observation(
            WORDS, (), 3, (GuessRecord(("A", "B", "E", "F"), "incorrect"),), "in_progress",
        )

        possible = {"".join(features.guess(index)) for index in features.possible_indices(observation)}
        legal = {"".join(features.guess(index)) for index in features.legal_indices(observation)}

        self.assertNotIn("ABEG", possible)
        self.assertIn("ABCD", possible)
        self.assertIn("ABEG", legal)
        self.assertTrue(possible < legal)

    def test_equal_legal_guesses_with_no_history(self):
        features = toy_features()
        observation = ConnectionsEnv(TOY_PUZZLE).reset(seed=7)

        np.testing.assert_array_equal(features.possible_indices(observation),
                                      features.legal_indices(observation))

    def test_are_empty_when_the_game_is_over(self):
        features = toy_features()
        observation = Observation((), TOY_PUZZLE.groups, 4, (), "won")

        self.assertEqual(len(features.possible_indices(observation)), 0)


@unittest.skipUnless(HAS_TRAINING_DEPS, "training dependencies are optional")
class PlayEpisodeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = write_puzzle(Path(directory.name))
        self.features = toy_features()

    def play(self, **options):
        from connections_rl.train import play_episode

        return play_episode(self.path, self.features, TableModel(TOY_SCORES), NoVectors(),
                            random.Random(0), **options)

    def test_rules_on_never_pick_a_ruled_out_guess(self):
        result, transitions = self.play(feedback_rules=True)

        for item in transitions:
            words = self.features.guess(item.action)
            self.assertTrue(allowed_by_feedback(words, item.before.guess_history), words)
        self.assertEqual(guessed_letters(transitions, self.features),
                         ["ABCE", "ABEF", "ABCD", "EFGH", "IJKL", "MNOP"])
        self.assertEqual(result["status"], "won")

    def test_rules_off_keep_the_plain_greedy_choice(self):
        result, transitions = self.play(feedback_rules=False)

        self.assertEqual(guessed_letters(transitions, self.features),
                         ["ABCE", "ABFG", "ABEF", "ABEG"])
        self.assertEqual(result["status"], "lost")

    def test_rules_are_off_by_default(self):
        _, default = self.play()
        _, off = self.play(feedback_rules=False)

        self.assertEqual(guessed_letters(default, self.features),
                         guessed_letters(off, self.features))

    def test_diagnostics_rank_every_unsolved_group_with_rules_on(self):
        result, _ = self.play(feedback_rules=True, diagnostics=True)

        for turn in result["diagnostic_turns"]:
            unsolved = 4 - sum(
                1 for earlier in result["diagnostic_turns"][:turn["turn"] - 1]
                if earlier["feedback"] == "correct"
            )
            self.assertEqual(len(turn["true_group_ranks"]), unsolved)
        self.assertEqual(result["diagnostic_turns"][1]["guess"], ["A", "B", "E", "F"])

    def test_random_networks_with_rules_on_never_pick_a_ruled_out_guess(self):
        from connections_rl.network import CandidateQNetwork
        from connections_rl.train import play_episode

        ruled_out_picks_without_rules = 0
        for seed in range(6):
            torch.manual_seed(seed)
            model = CandidateQNetwork(hidden=8).eval()
            features = toy_features(seed)
            for feedback_rules in (True, False):
                _, transitions = play_episode(self.path, features, model, NoVectors(),
                                              random.Random(seed), feedback_rules=feedback_rules)
                picks = [allowed_by_feedback(features.guess(item.action), item.before.guess_history)
                         for item in transitions]
                if feedback_rules:
                    with self.subTest(seed=seed):
                        self.assertTrue(all(picks))
                else:
                    ruled_out_picks_without_rules += picks.count(False)
        # Without the rules the same networks do pick ruled-out guesses, so
        # the check above is not passing by accident.
        self.assertGreater(ruled_out_picks_without_rules, 0)


@unittest.skipUnless(HAS_TRAINING_DEPS, "training dependencies are optional")
class TrainingPathTests(unittest.TestCase):
    def test_evaluate_applies_the_rules_to_every_validation_game(self):
        from connections_rl.train import evaluate

        with tempfile.TemporaryDirectory() as directory:
            paths = [write_puzzle(Path(directory))]
            features = toy_features()
            with contextlib.redirect_stdout(io.StringIO()):
                on = evaluate(paths, lambda _: features, TableModel(TOY_SCORES), NoVectors(),
                              feedback_rules=True)
                off = evaluate(paths, lambda _: features, TableModel(TOY_SCORES), NoVectors())

        self.assertEqual((on["wins"], off["wins"]), (1, 0))

    def test_reinforcement_epoch_plays_training_games_without_the_rules(self):
        from connections_rl import train
        from connections_rl.network import CandidateQNetwork

        used_rules = []

        def recording_play_episode(path, features, model, vectors, rng, epsilon=0.0,
                                   diagnostics=False, feedback_rules=False):
            used_rules.append(feedback_rules)
            return {"groups_solved": 0, "status": "lost"}, []

        model = CandidateQNetwork(hidden=4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        paths = [Path(f"train-{index}.json") for index in range(3)]
        with mock.patch.object(train, "play_episode", recording_play_episode):
            train.reinforcement_epoch(model, paths, lambda _: None, NoVectors(), optimizer, seed=0)

        self.assertEqual(used_rules, [False, False, False])


@unittest.skipUnless(HAS_TRAINING_DEPS, "training dependencies are optional")
class PlayNetworkTests(unittest.TestCase):
    def setUp(self):
        env = ConnectionsEnv(TOY_PUZZLE)
        env.reset(seed=7)
        self.observation = env.step(("A", "B", "C", "E")).observation
        self.features = toy_features()

    def choose(self, **options) -> str:
        from connections_rl.play_network import choose_action

        action = choose_action(TableModel(TOY_SCORES), self.features, self.observation,
                               NoVectors(), **options)
        return "".join(sorted(self.features.guess(action)))

    def test_rules_on_skip_a_guess_the_one_away_ruled_out(self):
        self.assertEqual(self.choose(feedback_rules=True), "ABEF")

    def test_rules_off_keep_the_plain_greedy_choice(self):
        self.assertEqual(self.choose(feedback_rules=False), "ABFG")
        self.assertEqual(self.choose(), "ABFG")


class EmptyWordNet:
    def lemmas(self, word, pos=None):
        return ()


@unittest.skipUnless(HAS_TRAINING_DEPS and importlib.util.find_spec("nltk"),
                     "training dependencies are optional")
class EvaluateCheckpointReportTests(unittest.TestCase):
    """End to end: a saved checkpoint replayed on a one-puzzle validation split."""

    def setUp(self):
        from connections_rl.network import CandidateQNetwork, VECTOR_DIM
        from scripts.build_fasttext_subset import build

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        puzzles = root / "puzzles"
        puzzles.mkdir()
        write_puzzle(puzzles)
        (puzzles / "manifest.json").write_text("{}", encoding="utf-8")
        manifest = hashlib.sha256((puzzles / "manifest.json").read_bytes()).hexdigest()
        split = root / "split.json"
        split.write_text(json.dumps({
            "manifest_sha256": manifest, "splits": {"train": [], "validation": ["toy"]},
        }), encoding="utf-8")
        source = root / "tiny.vec.gz"
        with gzip.open(source, "wb") as stream:
            stream.write(f"1 {VECTOR_DIM}\na {' '.join(['0.5'] * VECTOR_DIM)}\n".encode())
        vectors = root / "tiny.sqlite3"
        metadata = build(source, vectors, {"a"})
        checkpoint = root / "toy.pt"
        torch.manual_seed(0)
        torch.save({
            "model_state": CandidateQNetwork().state_dict(), "seed": 7,
            "manifest_sha256": manifest, "vector_source_sha256": metadata["source_sha256"],
        }, checkpoint)
        self.root = root
        self.arguments = [
            "--puzzles", str(puzzles), "--split", str(split), "--vectors", str(vectors),
            "--feature-cache", str(root / "features"), "--evaluate-checkpoint", str(checkpoint),
        ]

    def run_report(self, *extra: str) -> dict:
        from connections_rl import train

        report = self.root / f"report{len(extra)}.json"
        with mock.patch.object(WordNetKnowledgeCache, "from_nltk",
                               lambda vectors: WordNetKnowledgeCache(EmptyWordNet(), vectors)), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(train.main([*self.arguments, "--report", str(report), *extra]), 0)
        return json.loads(report.read_text(encoding="utf-8"))

    def test_report_records_rules_on(self):
        report = self.run_report("--feedback-rules")

        self.assertIs(report["feedback_rules"], True)
        self.assertEqual(report["validation"]["count"], 1)

    def test_report_records_rules_off_by_default(self):
        report = self.run_report()

        self.assertIs(report["feedback_rules"], False)


if __name__ == "__main__":
    unittest.main()
