"""Read a language model's reply: its guessed words, its reason and its prose.

The model is asked for ``{"reason": "...", "words": ["W1", "W2", "W3", "W4"]}``,
but replies also carry prose, code fences, several JSON objects or broken
JSON. Model output is untrusted, so every reader here checks the shape of
what it finds and returns ``None`` rather than guess.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass

_DECODER = json.JSONDecoder()


@dataclass(frozen=True)
class _JsonObject:
    """One JSON object decoded from a reply, with where it sat in the text."""

    fields: dict
    start: int
    end: int


def _top_level_values(text: str, opener: str) -> Iterator[tuple[object, int, int]]:
    """Decode each JSON value that starts at ``opener`` and is not inside another.

    Yields ``(value, start, end)``. Text that does not decode is skipped.
    """
    index = text.find(opener)
    while index != -1:
        try:
            value, end = _DECODER.raw_decode(text, index)
        except json.JSONDecodeError:
            index = text.find(opener, index + 1)
            continue
        yield value, index, end
        index = text.find(opener, end)


def _json_objects(text: str) -> list[_JsonObject]:
    return [
        _JsonObject(value, start, end)
        for value, start, end in _top_level_values(text, "{")
        if isinstance(value, dict)
    ]


def _string_list(value: object) -> list[str] | None:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return [item.strip() for item in value]
    return None


def _four_words(value: object) -> list[str] | None:
    words = _string_list(value)
    return words if words is not None and len(words) == 4 else None


def _guess_object(text: str) -> dict | None:
    """The last JSON object whose ``words`` is a list of exactly four strings."""
    for found in reversed(_json_objects(text)):
        if _four_words(found.fields.get("words")) is not None:
            return found.fields
    return None


def _bracketed_guess(text: str) -> list[str] | None:
    """The last bare ``["W1", "W2", "W3", "W4"]`` list in a reply with no JSON object.

    It runs only when the reply has no ``{`` at all, so it can never read the
    keys or values of a broken JSON object.
    """
    if "{" in text:
        return None
    for value, _, _ in reversed(list(_top_level_values(text, "["))):
        if (words := _four_words(value)) is not None:
            return words
    return None


def parse_guess(text: str | None) -> list[str] | None:
    """Return the four words a reply guesses, or ``None`` if it has no clear guess."""
    if not text:
        return None
    guess = _guess_object(text)
    if guess is not None:
        return _four_words(guess.get("words"))
    return _bracketed_guess(text)


def proposed_words(text: str | None) -> list[str] | None:
    """Return the words the model meant to guess, even if there are not four.

    A four-word guess wins. Otherwise this is the last ``words`` list of
    strings of any length, so the caller can tell the model how many words it
    gave. ``None`` means the reply has no words list at all.
    """
    guess = parse_guess(text)
    if guess is not None or not text:
        return guess
    for found in reversed(_json_objects(text)):
        if (words := _string_list(found.fields.get("words"))) is not None:
            return words
    return None


def _shorten(text: str, max_len: int) -> str:
    return text[:max_len].rstrip() + "…" if len(text) > max_len else text


def parse_reason(text: str | None, max_len: int = 400) -> str | None:
    """Return the ``reason`` from the JSON object that supplied the guess.

    The reason comes from the same object as the words ``parse_guess`` picks,
    so a reply with several objects never pairs one guess with another's
    reason. Returns ``None`` when that object has no non-blank string reason.
    """
    guess = _guess_object(text) if text else None
    reason = guess.get("reason") if guess is not None else None
    if not isinstance(reason, str) or not reason.strip():
        return None
    return _shorten(reason.strip(), max_len)


def extract_rationale(text: str | None, max_len: int = 400) -> str | None:
    """Return the reply's prose with its JSON objects and code fences removed.

    Whitespace is collapsed and long prose is cut to ``max_len`` characters.
    Returns ``None`` when the reply was only JSON.
    """
    if not text:
        return None
    pieces, position = [], 0
    for found in _json_objects(text):
        pieces.append(text[position:found.start])
        position = found.end
    pieces.append(text[position:])
    prose = re.sub(r"```[A-Za-z]*", " ", " ".join(pieces))
    prose = re.sub(r"\s+", " ", prose).strip()
    return _shorten(prose, max_len) if prose else None
