"""Text utilities shared by retrieval, generation and validation.

Everything here is deterministic and dependency-free so the pipeline replays
identically from a clean checkout.
"""
from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_NEGATION = re.compile(r"\b(?:not|no|never|cannot|without|neither|nor|none)\b|n['’]t\b")

STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be because been before
    being below between both but by can cannot could d did do does doing down during each few for
    from further get got had has have having he her here hers him his how i if in into is it its
    itself just ll m may me might more most must my myself no nor not of off on once only or other
    our ours out over own please re s same she should so some such t than that the their theirs
    them then there these they this those through to too under until up ve very was we were what
    when where which while who whom why will with would you your yours yourself
    """.split()
)


def stem(word: str) -> str:
    """Light suffix stripper: enough to match manually/manual, accepted/acceptable,
    withdrawals/withdrawal, expires/expire without pulling in NLTK."""
    if len(word) <= 3 or word.isdigit():
        return word
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for suffix in ("ingly", "edly", "ably", "ing", "able", "ible", "ed", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) >= 5:
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, drop stopwords, stem. Order preserved (duplicates kept)."""
    return [stem(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def term_set(text: str) -> set[str]:
    return set(tokenize(text))


def raw_words(text: str) -> list[str]:
    """Lowercased non-stopword words without stemming (for char n-grams)."""
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text.strip()) if s.strip()]


def numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(text))


def has_negation(text: str) -> bool:
    return bool(_NEGATION.search(text.lower()))


def unique(items) -> list:
    """Order-preserving de-duplication."""
    return list(dict.fromkeys(items))
