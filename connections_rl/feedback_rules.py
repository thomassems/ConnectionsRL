"""Rule out guesses that earlier wrong-guess feedback has already disproved.

Two exact rules follow from how the game grades a wrong guess:

- After "incorrect", every true group shares at most two words with that
  guess. A candidate sharing three or more of its words cannot be a group.
- After "one_away", one true group holds three of its words and another holds
  the fourth. A candidate sharing exactly two of its words cannot be a group.

A correct guess adds no rule: its words leave the board.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

from .environment import GuessRecord


def still_possible(
    candidates: Sequence[Collection[str]], history: Sequence[GuessRecord]
) -> tuple[bool, ...]:
    """Return one flag per candidate: True if no feedback has ruled it out.

    Pass every legal guess. Real feedback always leaves the unsolved groups
    possible, so a history that rules out every legal guess did not come from a
    real game: that raises ``ValueError``.
    """
    possible = tuple(
        not any(_rules_out(record, set(words)) for record in history)
        for words in candidates
    )
    if possible and not any(possible):
        raise ValueError(
            "the guess history rules out every candidate; with every legal guess passed "
            "in, real game feedback never does this"
        )
    return possible


def _rules_out(record: GuessRecord, words: set[str]) -> bool:
    shared = len(words.intersection(record.words))
    if record.feedback == "incorrect":
        return shared >= 3
    if record.feedback == "one_away":
        return shared == 2
    return False
