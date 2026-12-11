"""Read the guess, the reason and the prose rationale out of a model reply."""

from __future__ import annotations

import json
import unittest

from connections_rl.llm_reply import (
    extract_rationale,
    parse_guess,
    parse_reason,
    proposed_words,
)

COLORS = ["RED", "BLUE", "GREEN", "GOLD"]
COLORS_JSON = json.dumps({"reason": "colors", "words": COLORS})


class ParseGuessTests(unittest.TestCase):
    def test_clean_json_reply_returns_its_four_words(self) -> None:
        self.assertEqual(parse_guess(COLORS_JSON), COLORS)

    def test_braces_in_prose_before_the_json_still_return_the_json_words(self) -> None:
        text = f"I first tried {{RED, BLUE}} as a pair. {COLORS_JSON}"
        self.assertEqual(parse_guess(text), COLORS)

    def test_braces_in_prose_after_the_json_still_return_the_json_words(self) -> None:
        text = f"{COLORS_JSON}\nIf wrong, try {{DOG, CAT}} next."
        self.assertEqual(parse_guess(text), COLORS)

    def test_the_last_valid_json_object_wins(self) -> None:
        first = json.dumps({"words": ["DOG", "CAT", "HORSE", "SHEEP"]})
        self.assertEqual(parse_guess(f"Maybe {first}. No, final: {COLORS_JSON}"), COLORS)

    def test_a_later_invalid_object_does_not_hide_an_earlier_valid_one(self) -> None:
        later = json.dumps({"words": ["DOG", "CAT", "HORSE"]})
        self.assertEqual(parse_guess(f"{COLORS_JSON} {later}"), COLORS)

    def test_trailing_comma_returns_none(self) -> None:
        text = '{"reason": "colors", "words": ["RED", "BLUE", "GREEN", "GOLD"],}'
        self.assertIsNone(parse_guess(text))

    def test_broken_json_never_returns_its_keys_as_words(self) -> None:
        text = '{"reason": "x", "colors": "y", "words": ["RED", "BLUE", "GREEN", "GOLD"],}'
        self.assertIsNone(parse_guess(text))

    def test_unescaped_quotes_in_the_reason_return_none_not_pieces_of_it(self) -> None:
        text = '{"reason": "All can precede "fire"", "words": ["CAMP", "BON", "WILD", "GUN"]}'
        self.assertIsNone(parse_guess(text))

    def test_words_as_a_string_returns_none(self) -> None:
        self.assertIsNone(parse_guess('{"words": "RED, BLUE, GREEN, GOLD"}'))

    def test_a_list_of_three_words_returns_none(self) -> None:
        self.assertIsNone(parse_guess('{"words": ["RED", "BLUE", "GREEN"]}'))

    def test_a_list_of_five_words_returns_none(self) -> None:
        self.assertIsNone(parse_guess('{"words": ["RED", "BLUE", "GREEN", "GOLD", "TAN"]}'))

    def test_non_string_words_return_none(self) -> None:
        self.assertIsNone(parse_guess('{"words": [1, 2, 3, 4]}'))
        self.assertIsNone(parse_guess('{"words": ["RED", null, "GREEN", "GOLD"]}'))

    def test_json_inside_a_code_fence_parses(self) -> None:
        self.assertEqual(parse_guess(f"```json\n{COLORS_JSON}\n```"), COLORS)

    def test_empty_reply_returns_none(self) -> None:
        self.assertIsNone(parse_guess(""))

    def test_none_reply_returns_none(self) -> None:
        self.assertIsNone(parse_guess(None))

    def test_words_are_stripped_of_surrounding_spaces(self) -> None:
        self.assertEqual(
            parse_guess('{"words": [" RED", "BLUE ", "GREEN", "GOLD"]}'), COLORS
        )

    def test_a_bare_bracketed_list_of_four_quoted_words_parses(self) -> None:
        self.assertEqual(parse_guess('My answer: ["RED", "BLUE", "GREEN", "GOLD"]'), COLORS)

    def test_a_bracketed_list_of_three_words_returns_none(self) -> None:
        self.assertIsNone(parse_guess('My answer: ["RED", "BLUE", "GREEN"]'))

    def test_loose_quoted_words_without_brackets_return_none(self) -> None:
        self.assertIsNone(parse_guess('words are "RED" "BLUE" "GREEN" "GOLD" probably'))

    def test_a_reply_with_no_guess_returns_none(self) -> None:
        self.assertIsNone(parse_guess("I am not sure yet."))


class ProposedWordsTests(unittest.TestCase):
    def test_returns_the_four_word_guess_when_there_is_one(self) -> None:
        self.assertEqual(proposed_words(COLORS_JSON), COLORS)

    def test_returns_a_words_list_of_another_length_when_no_four_word_guess_exists(self) -> None:
        self.assertEqual(
            proposed_words('{"words": ["RED", "BLUE", "GREEN"]}'), ["RED", "BLUE", "GREEN"]
        )

    def test_returns_none_when_no_words_list_exists(self) -> None:
        self.assertIsNone(proposed_words('{"reason": "colors"}'))
        self.assertIsNone(proposed_words(None))


class ParseReasonTests(unittest.TestCase):
    def test_a_reply_with_a_reason_returns_it(self) -> None:
        self.assertEqual(parse_reason(COLORS_JSON), "colors")

    def test_a_reason_over_400_characters_is_cut_and_ends_with_an_ellipsis(self) -> None:
        reason = parse_reason(json.dumps({"reason": "x" * 450, "words": COLORS}))
        self.assertIsNotNone(reason)
        assert reason is not None
        self.assertEqual(len(reason), 401)
        self.assertTrue(reason.endswith("…"))

    def test_a_reason_of_exactly_400_characters_is_kept_whole(self) -> None:
        reason = parse_reason(json.dumps({"reason": "x" * 400, "words": COLORS}))
        self.assertEqual(reason, "x" * 400)

    def test_a_reply_without_a_reason_returns_none(self) -> None:
        self.assertIsNone(parse_reason(json.dumps({"words": COLORS})))

    def test_a_blank_or_non_string_reason_returns_none(self) -> None:
        self.assertIsNone(parse_reason(json.dumps({"reason": "  ", "words": COLORS})))
        self.assertIsNone(parse_reason(json.dumps({"reason": 7, "words": COLORS})))

    def test_the_reason_comes_from_the_object_that_supplied_the_guess(self) -> None:
        first = json.dumps({"reason": "first idea", "words": ["DOG", "CAT", "HORSE", "SHEEP"]})
        later = json.dumps({"reason": "not a guess", "words": ["DOG"]})
        self.assertEqual(parse_reason(f"{first} {COLORS_JSON} {later}"), "colors")

    def test_no_json_returns_none(self) -> None:
        self.assertIsNone(parse_reason("These are all colors."))
        self.assertIsNone(parse_reason(None))


class ExtractRationaleTests(unittest.TestCase):
    def test_prose_plus_json_returns_the_prose(self) -> None:
        text = f"These are all colors.\n{COLORS_JSON}"
        self.assertEqual(extract_rationale(text), "These are all colors.")

    def test_a_json_only_reply_returns_none(self) -> None:
        self.assertIsNone(extract_rationale(COLORS_JSON))

    def test_prose_over_400_characters_is_cut_and_ends_with_an_ellipsis(self) -> None:
        rationale = extract_rationale("y" * 450 + COLORS_JSON)
        self.assertIsNotNone(rationale)
        assert rationale is not None
        self.assertEqual(len(rationale), 401)
        self.assertTrue(rationale.endswith("…"))

    def test_braces_in_the_prose_are_kept(self) -> None:
        text = f"The {{blank}} pattern fits. {COLORS_JSON}"
        self.assertEqual(extract_rationale(text), "The {blank} pattern fits.")

    def test_code_fence_markers_around_the_json_are_dropped(self) -> None:
        text = f"These are all colors.\n```json\n{COLORS_JSON}\n```"
        self.assertEqual(extract_rationale(text), "These are all colors.")

    def test_whitespace_is_collapsed(self) -> None:
        self.assertEqual(extract_rationale("These  are\n\ncolors."), "These are colors.")

    def test_empty_and_none_replies_return_none(self) -> None:
        self.assertIsNone(extract_rationale(""))
        self.assertIsNone(extract_rationale(None))


if __name__ == "__main__":
    unittest.main()
