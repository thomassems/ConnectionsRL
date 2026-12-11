"""Decide whether a model's words form a legal guess, and if not, exactly why.

Words are matched to the board loosely (case, accents, curly quotes) but a
legal guess always holds the exact board words, so the environment accepts it.
These are pure functions of the observation, so they are easy to test.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .environment import Observation

FourWords = tuple[str, str, str, str]

RejectionReason = Literal[
    "no_guess",
    "wrong_count",
    "not_in_play",
    "already_solved",
    "duplicate_word",
    "repeated_guess",
]

_CURLY_QUOTES = str.maketrans({"’": "'", "‘": "'"})


@dataclass(frozen=True)
class LegalGuess:
    words: FourWords


@dataclass(frozen=True)
class IllegalGuess:
    """Why a reply was rejected, and the words the reason is about."""

    reason: RejectionReason
    words: tuple[str, ...] = ()


def normalize_word(word: str) -> str:
    """Fold a word for loose matching: NFKC, straight quotes, casefold, no accents."""
    folded = unicodedata.normalize("NFKC", word).translate(_CURLY_QUOTES).casefold()
    decomposed = unicodedata.normalize("NFKD", folded)
    return "".join(char for char in decomposed if not unicodedata.combining(char)).strip()


def match_word(word: str, board: Sequence[str]) -> str | None:
    """Return the board word the model meant, or ``None``.

    An exact match wins. Otherwise the loose form must match exactly one board
    word, so two board words that fold alike are never confused.
    """
    if word in board:
        return word
    key = normalize_word(word)
    matches = [candidate for candidate in board if normalize_word(candidate) == key]
    return matches[0] if len(matches) == 1 else None


def _duplicates(words: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    repeated: list[str] = []
    for word in words:
        if word in seen and word not in repeated:
            repeated.append(word)
        seen.add(word)
    return tuple(repeated)


def _off_board(missing: Sequence[str], observation: Observation) -> IllegalGuess:
    """Explain words that are not in play: unknown words first, then solved ones."""
    solved_words = [word for group in observation.solved_groups for word in group.words]
    solved = [match_word(word, solved_words) for word in missing]
    unknown = tuple(word for word, match in zip(missing, solved) if match is None)
    if unknown:
        return IllegalGuess("not_in_play", unknown)
    return IllegalGuess("already_solved", tuple(match for match in solved if match is not None))


def check_guess(words: Sequence[str], observation: Observation) -> LegalGuess | IllegalGuess:
    """Check the model's words against the board, in a fixed order of reasons.

    The order is: wrong number of words, a word not on the board, a word from a
    solved group, a duplicate word, then a combination already guessed.
    """
    if len(words) != 4:
        return IllegalGuess("wrong_count", tuple(words))
    matches = [match_word(word, observation.remaining_words) for word in words]
    missing = [word for word, match in zip(words, matches) if match is None]
    if missing:
        return _off_board(missing, observation)
    resolved = tuple(match for match in matches if match is not None)
    if repeated := _duplicates(resolved):
        return IllegalGuess("duplicate_word", repeated)
    guessed = {frozenset(record.words) for record in observation.guess_history}
    if frozenset(resolved) in guessed:
        return IllegalGuess("repeated_guess", resolved)
    return LegalGuess((resolved[0], resolved[1], resolved[2], resolved[3]))
