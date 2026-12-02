"""Okapi BM25 keyword retrieval (standard library only).

Why BM25 rather than embeddings:

* the corpus is small and written in controlled language;
* results are explainable, because every hit reports its ``matched_terms``;
* it is fully deterministic;
* nothing has to be downloaded.

This is the same reasoning v1 used for policy wording. Whether a local embedding model would
retrieve better is an evaluation question for M7 (it would need an extra model pulled into
Ollama, so ask first).

Each ``KnowledgeSession`` searches an index built **only from the sections that agent may
read**. Restricted text therefore cannot even influence term statistics or ranking for an
agent that is not allowed to see it.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an the and or of to in on at for by with from as is are was were be been being it its this that these "
    "those if any all we our us you your i my me will may can could would should has have had do does did "
    "which who what when where how than then there their they them he she his her so such about into also "
    "only up out per each must".split()
)
# Suffixes stripped by the small stemmer, in priority order, with their replacements.
_SUFFIXES = (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", "e"), ("s", ""))


def stem(token: str) -> str:
    """A tiny, deterministic suffix stripper: 'verified', 'verifies' and 'verify' share a stem.

    It only needs to be consistent, because the same function is applied to queries and text.
    """
    if len(token) <= 3 or not token.isalpha():
        return token
    for suffix, replacement in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "s" and token.endswith("ss"):
                break  # "process", "access"
            token = token[: -len(suffix)] + replacement
            break
    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lower-case, split on non-alphanumerics, drop stopwords and single characters, stem."""
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass(frozen=True)
class Hit:
    key: str
    score: float
    matched_terms: tuple[str, ...]


class Bm25Index:
    """BM25 over a fixed list of ``(key, text)`` documents, in a fixed order."""

    def __init__(self, documents: Sequence[tuple[str, str]], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.keys = [key for key, _ in documents]
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("index keys must be unique")
        self.k1, self.b = k1, b
        tokenised = [tokenize(text) for _, text in documents]
        self.term_counts = [Counter(tokens) for tokens in tokenised]
        self.lengths = [len(tokens) for tokens in tokenised]
        self.average_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        frequency: Counter[str] = Counter()
        for tokens in tokenised:
            frequency.update(set(tokens))
        total = len(tokenised)
        self.idf = {term: math.log(1 + (total - df + 0.5) / (df + 0.5)) for term, df in frequency.items()}

    def __len__(self) -> int:
        return len(self.keys)

    def search(self, query: str, *, top_k: int, allowed: frozenset[str] | None = None) -> list[Hit]:
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:
            return []
        scored: list[tuple[float, int, list[str]]] = []
        for position, counts in enumerate(self.term_counts):
            if allowed is not None and self.keys[position] not in allowed:
                continue
            norm = 1 - self.b + self.b * self.lengths[position] / self.average_length
            total, matched = 0.0, []
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    matched.append(term)
                    total += self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * norm)
            if total > 0:
                scored.append((total, position, matched))
        # Highest score first; ties keep index order, so results never depend on hash seeds.
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [Hit(self.keys[pos], round(score, 4), tuple(matched)) for score, pos, matched in scored[:top_k]]
