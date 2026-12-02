"""Keyword retrieval over fictional policy clauses (BM25, standard library only).

Why keyword search first: the corpus is small (about 25 clauses per policy), the wording is
controlled, results are fully explainable (``matched_terms``), and nothing extra has to be
downloaded. Whether local semantic search would add enough to justify an embedding model
is a question for the evaluation in Milestone 5.

Safety property: every search is scoped to exactly ONE policy product and version. Callers
cannot get a mixture of versions, and the LLM tools (Milestone 3) take the product and
version from the claim record rather than from the model.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from claims_assistant.claim_schema import POLICY_VERSION_PATTERN, PRODUCT_ID_PATTERN
from claims_assistant.policies.loader import PolicyClause, PolicyLibrary, PolicyNotFoundError
from claims_assistant.validation import FieldStatus, resolve_field

MAX_QUERY_CHARS = 200
MAX_TOP_K = 10

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an the and or of to in on at for by with from as is are was were be been being it its "
    "this that these those if any all we our us you your i my me will may can could would should "
    "has have had do does did which who what when where how than then there their they them he "
    "she his her so such about into also only up out per each".split()
)
# Suffixes stripped by the tiny stemmer, in priority order, with their replacements.
_SUFFIXES = (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", "e"), ("s", ""))


def stem(token: str) -> str:
    """Very small suffix stripper so that 'damaged', 'damages' and 'damage' all match.

    Deliberately simple and deterministic; it only needs to be consistent, because the
    same function is applied to both queries and clauses.
    """
    if len(token) <= 3 or not token.isalpha():
        return token
    for suffix, replacement in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "s" and token.endswith("ss"):
                break  # "glass", "excess"
            token = token[: -len(suffix)] + replacement
            break
    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lower-case, split on non-alphanumerics, drop stopwords, stem."""
    return [stem(token) for token in _TOKEN.findall(text.lower()) if token not in STOPWORDS and len(token) > 1]


class RetrievedClause(BaseModel):
    """A clause returned by a search, with the evidence for why it matched."""

    model_config = ConfigDict(frozen=True)

    clause: PolicyClause
    rank: int
    score: float
    matched_terms: list[str]

    @property
    def citation_id(self) -> str:
        return self.clause.citation_id


class _Bm25Index:
    """Okapi BM25 over the clauses of one policy document."""

    def __init__(self, clauses: Sequence[PolicyClause], k1: float, b: float) -> None:
        self.clauses = list(clauses)
        self.k1, self.b = k1, b
        # The title is counted twice so that a clause about "Windscreen excess" outranks
        # one that merely mentions the windscreen excess in passing.
        documents = [tokenize(f"{c.title} {c.title} {c.part_title} {c.text}") for c in self.clauses]
        self.term_counts = [Counter(document) for document in documents]
        self.lengths = [len(document) for document in documents]
        self.average_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        document_frequency: Counter[str] = Counter()
        for document in documents:
            document_frequency.update(set(document))
        total = len(documents)
        self.idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def score(self, terms: Sequence[str]) -> list[tuple[float, int, list[str]]]:
        results = []
        for position, counts in enumerate(self.term_counts):
            total, matched = 0.0, []
            length_norm = 1 - self.b + self.b * self.lengths[position] / self.average_length
            for term in terms:
                frequency = counts.get(term, 0)
                if frequency:
                    matched.append(term)
                    total += self.idf[term] * frequency * (self.k1 + 1) / (frequency + self.k1 * length_norm)
            if total > 0:
                results.append((total, position, matched))
        # Highest score first; ties keep document order so results are deterministic.
        results.sort(key=lambda item: (-item[0], item[1]))
        return results


class PolicyRetriever:
    """Searches the clauses of one policy version at a time."""

    def __init__(self, library: PolicyLibrary, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.library = library
        self._indexes = {document.key: _Bm25Index(document.clauses, k1, b) for document in library.documents()}

    def search(self, query: str, product_id: str, version: str, top_k: int = 3) -> list[RetrievedClause]:
        """Return up to ``top_k`` clauses of ``product_id@version`` that match ``query``.

        Clauses with no matching term are never returned, so the result can be shorter
        than ``top_k`` or empty.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty text")
        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"query must be at most {MAX_QUERY_CHARS} characters")
        if not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}")
        index = self._indexes.get((product_id, version))
        if index is None:
            raise PolicyNotFoundError(f"no policy wording for {product_id}@{version}")

        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:
            return []
        ranked = index.score(terms)[:top_k]
        return [
            RetrievedClause(clause=index.clauses[position], rank=rank, score=round(score, 4), matched_terms=matched)
            for rank, (score, position, matched) in enumerate(ranked, start=1)
        ]

    def search_for_claim(
        self, record: Mapping[str, Any], queries: Sequence[str] | None = None, top_k_per_query: int = 2
    ) -> list[RetrievedClause]:
        """Deterministic retrieval for a claim: run several queries, merge, de-duplicate.

        Uses ``standard_queries`` for the claim's incident type when ``queries`` is None.
        This is the retrieval used by the deterministic baseline and by the fallback report.
        Queries every claim shares (``COMMON_QUERIES``) take only their single best match, so
        broad words such as "information" do not pull in loosely related clauses.
        """
        product_id, version = policy_key_for_claim(record)
        if queries is None:
            incident_type = resolve_field(record, "incident.type")
            queries = standard_queries(incident_type.value if incident_type.status is FieldStatus.PRESENT else None)
        merged: dict[str, RetrievedClause] = {}
        for query in queries:
            top_k = 1 if query in COMMON_QUERIES else top_k_per_query
            for result in self.search(query, product_id, version, top_k=top_k):
                merged.setdefault(result.citation_id, result)
        return [
            result.model_copy(update={"rank": rank}) for rank, result in enumerate(merged.values(), start=1)
        ]


# Deterministic queries per incident type: the "baseline" a rules engine would use.
STANDARD_QUERIES: dict[str, tuple[str, ...]] = {
    "collision": ("accidental damage collision", "damage to other people's property", "no excess other driver"),
    "theft": ("theft stolen car", "report theft police", "keys left unattended car"),
    "vandalism": ("malicious damage vandalism", "report vandalism police"),
    "weather": ("storm hail flood damage",),
    "fire": ("fire damage", "electrical breakdown fault"),
    "glass": ("windscreen window glass", "windscreen excess"),
    "other": ("what we cover",),
}
COMMON_QUERIES: tuple[str, ...] = ("information we need to assess a claim",)


def standard_queries(incident_type: str | None) -> list[str]:
    """Queries for an incident type, plus queries every claim needs."""
    specific = STANDARD_QUERIES.get(incident_type or "", STANDARD_QUERIES["other"])
    return [*specific, *COMMON_QUERIES]


def policy_key_for_claim(record: Mapping[str, Any]) -> tuple[str, str]:
    """Return the claim's (product_id, version), or raise if either is missing or invalid.

    Retrieval never guesses a policy version: searching the wrong wording would produce
    confidently wrong citations.
    """
    product = resolve_field(record, "policy.product_id")
    version = resolve_field(record, "policy.version")
    product_ok = product.status is FieldStatus.PRESENT and isinstance(product.value, str) \
        and PRODUCT_ID_PATTERN.fullmatch(product.value) is not None
    version_ok = version.status is FieldStatus.PRESENT and isinstance(version.value, str) \
        and POLICY_VERSION_PATTERN.fullmatch(version.value) is not None
    if not (product_ok and version_ok):
        raise PolicyNotFoundError(
            "the claim does not record a valid policy product and version, so no policy wording can be selected"
        )
    return product.value, version.value
