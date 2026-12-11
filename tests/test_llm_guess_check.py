"""Match a model's words to the board and say exactly why a guess is illegal."""

from __future__ import annotations

import unittest

from connections_rl.environment import GuessRecord, Observation
from connections_rl.llm_guess_check import (
    IllegalGuess,
    LegalGuess,
    check_guess,
    match_word,
)
from connections_rl.puzzle import Group

SOLVED = Group("Colors", "yellow", ("RED", "BLUE", "GREEN", "GOLD"))
IN_PLAY = (
    "DOG", "CAT", "HORSE", "SHEEP",
    "APPLE", "PEAR", "BANANA", "PEACH",
    "CIRCLE", "SQUARE", "TRIANGLE", "OVAL",
)
HISTORY = (
    GuessRecord(("RED", "BLUE", "GREEN", "GOLD"), "correct", SOLVED),
    GuessRecord(("DOG", "CAT", "APPLE", "PEAR"), "incorrect"),
)
OBSERVATION = Observation(
    remaining_words=IN_PLAY,
    solved_groups=(SOLVED,),
    mistakes_left=3,
    guess_history=HISTORY,
    status="in_progress",
)
UNICODE_BOARD = ("PANDORA’S BOX", "POKÉMON", "HORNETS’ NEST", "RISQUÉ", "RED")


class MatchWordTests(unittest.TestCase):
    def test_a_straight_apostrophe_matches_a_curly_one(self) -> None:
        self.assertEqual(match_word("PANDORA'S BOX", UNICODE_BOARD), "PANDORA’S BOX")

    def test_a_left_curly_quote_matches_a_right_curly_one(self) -> None:
        self.assertEqual(match_word("PANDORA‘S BOX", UNICODE_BOARD), "PANDORA’S BOX")

    def test_a_word_without_its_accent_matches(self) -> None:
        self.assertEqual(match_word("POKEMON", UNICODE_BOARD), "POKÉMON")

    def test_a_lowercase_accented_word_matches(self) -> None:
        self.assertEqual(match_word("pokémon", UNICODE_BOARD), "POKÉMON")

    def test_a_decomposed_accent_matches(self) -> None:
        self.assertEqual(match_word("POKÉMON", UNICODE_BOARD), "POKÉMON")

    def test_case_is_ignored(self) -> None:
        self.assertEqual(match_word("red", UNICODE_BOARD), "RED")

    def test_surrounding_spaces_are_ignored(self) -> None:
        self.assertEqual(match_word(" risque ", UNICODE_BOARD), "RISQUÉ")

    def test_a_word_not_on_the_board_is_rejected(self) -> None:
        self.assertIsNone(match_word("ZEBRA", UNICODE_BOARD))

    def test_an_empty_word_is_rejected(self) -> None:
        self.assertIsNone(match_word("", UNICODE_BOARD))

    def test_an_exact_match_wins_when_two_board_words_normalize_alike(self) -> None:
        board = ("RESUME", "RÉSUMÉ")
        self.assertEqual(match_word("RÉSUMÉ", board), "RÉSUMÉ")
        self.assertEqual(match_word("RESUME", board), "RESUME")

    def test_an_ambiguous_loose_match_is_rejected(self) -> None:
        self.assertIsNone(match_word("resume", ("RESUME", "RÉSUMÉ")))


class CheckGuessTests(unittest.TestCase):
    def test_a_legal_guess_returns_the_exact_board_words_in_order(self) -> None:
        self.assertEqual(
            check_guess(["sheep", "Dog", "CAT", "horse"], OBSERVATION),
            LegalGuess(("SHEEP", "DOG", "CAT", "HORSE")),
        )

    def test_unicode_variants_resolve_to_the_board_words(self) -> None:
        observation = Observation(
            remaining_words=("PANDORA’S BOX", "POKÉMON", "HORNETS’ NEST", "RISQUÉ"),
            solved_groups=(),
            mistakes_left=4,
            guess_history=(),
            status="in_progress",
        )
        self.assertEqual(
            check_guess(["pandora's box", "Pokemon", "HORNETS' NEST", "risque"], observation),
            LegalGuess(("PANDORA’S BOX", "POKÉMON", "HORNETS’ NEST", "RISQUÉ")),
        )

    def test_three_words_is_the_wrong_number(self) -> None:
        self.assertEqual(
            check_guess(["DOG", "CAT", "HORSE"], OBSERVATION),
            IllegalGuess("wrong_count", ("DOG", "CAT", "HORSE")),
        )

    def test_five_words_is_the_wrong_number(self) -> None:
        words = ["DOG", "CAT", "HORSE", "SHEEP", "PEAR"]
        self.assertEqual(
            check_guess(words, OBSERVATION), IllegalGuess("wrong_count", tuple(words))
        )

    def test_no_words_is_the_wrong_number(self) -> None:
        self.assertEqual(check_guess([], OBSERVATION), IllegalGuess("wrong_count", ()))

    def test_a_word_not_on_the_board_is_not_in_play(self) -> None:
        self.assertEqual(
            check_guess(["DOG", "CAT", "HORSE", "ZEBRA"], OBSERVATION),
            IllegalGuess("not_in_play", ("ZEBRA",)),
        )

    def test_a_word_from_a_solved_group_is_reported_as_solved(self) -> None:
        self.assertEqual(
            check_guess(["red", "CAT", "HORSE", "SHEEP"], OBSERVATION),
            IllegalGuess("already_solved", ("RED",)),
        )

    def test_an_unknown_word_is_reported_before_a_solved_word(self) -> None:
        self.assertEqual(
            check_guess(["RED", "ZEBRA", "CAT", "DOG"], OBSERVATION),
            IllegalGuess("not_in_play", ("ZEBRA",)),
        )

    def test_the_same_word_twice_is_a_duplicate(self) -> None:
        self.assertEqual(
            check_guess(["DOG", "dog", "CAT", "HORSE"], OBSERVATION),
            IllegalGuess("duplicate_word", ("DOG",)),
        )

    def test_a_combination_already_guessed_is_a_repeat(self) -> None:
        self.assertEqual(
            check_guess(["pear", "APPLE", "CAT", "DOG"], OBSERVATION),
            IllegalGuess("repeated_guess", ("PEAR", "APPLE", "CAT", "DOG")),
        )


if __name__ == "__main__":
    unittest.main()
