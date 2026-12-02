"""BM25 keyword retrieval, version isolation and claim-to-policy selection."""

from __future__ import annotations

from typing import Any

import pytest

from claims_assistant.policies import (
    PolicyLibrary,
    PolicyNotFoundError,
    PolicyRetriever,
    parse_policy_markdown,
    policy_key_for_claim,
    standard_queries,
    tokenize,
)
from claims_assistant.policies.retriever import COMMON_QUERIES, stem


def _policy(version: str, windscreen_text: str) -> str:
    return f"""---
product_id: TST-COMP
version: {version}
title: Test Policy
---
## 1 Cover
### 1.1 Theft
We cover theft of your car if it is stolen.
### 1.2 Windscreen
We cover a cracked windscreen. {windscreen_text}
### 1.3 Fire
We cover fire damage to your car.
## 2 Excess
### 2.1 Basic excess
A basic excess applies to each claim.
"""


@pytest.fixture
def retriever() -> PolicyRetriever:
    library = PolicyLibrary([
        parse_policy_markdown(_policy("2024.1", "Old wording: a glass excess of $150 applies."), "v2024.md"),
        parse_policy_markdown(_policy("2025.1", "New wording: no excess for the first glass claim."), "v2025.md"),
    ])
    return PolicyRetriever(library)


# --------------------------------------------------------------------------
# Tokenising
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("damage", "damag"), ("damaged", "damag"), ("damages", "damag"),
        ("excess", "excess"), ("excesses", "excess"), ("glass", "glass"),
        ("keys", "key"), ("policies", "policy"), ("parked", "park"), ("parking", "park"),
        ("covered", "cover"), ("covers", "cover"), ("car", "car"), ("2025", "2025"),
    ],
)
def test_stem_maps_word_forms_together(word: str, expected: str) -> None:
    assert stem(word) == expected


def test_tokenize_lowercases_drops_stopwords_and_stems() -> None:
    assert tokenize("The car WAS stolen from your driveway!") == ["car", "stolen", "driveway"]


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------


def test_most_relevant_clause_ranks_first_with_evidence(retriever: PolicyRetriever) -> None:
    [first, *_] = retriever.search("stolen car theft", "TST-COMP", "2025.1")

    assert first.clause.citation_id == "TST-COMP@2025.1#1.1"
    assert first.rank == 1
    assert set(first.matched_terms) == {"stolen", "car", "theft"}
    assert first.score > 0


def test_search_never_mixes_policy_versions(retriever: PolicyRetriever) -> None:
    old = retriever.search("windscreen excess", "TST-COMP", "2024.1", top_k=10)
    new = retriever.search("windscreen excess", "TST-COMP", "2025.1", top_k=10)

    assert {result.clause.version for result in old} == {"2024.1"}
    assert {result.clause.version for result in new} == {"2025.1"}
    assert "$150" in old[0].clause.text
    assert "first glass claim" in new[0].clause.text


def test_clauses_without_any_matching_term_are_not_returned(retriever: PolicyRetriever) -> None:
    assert retriever.search("submarine periscope", "TST-COMP", "2025.1") == []
    assert retriever.search("the and of", "TST-COMP", "2025.1") == []  # only stopwords


def test_top_k_limits_results(retriever: PolicyRetriever) -> None:
    assert len(retriever.search("car", "TST-COMP", "2025.1", top_k=1)) == 1


def test_results_are_deterministic(retriever: PolicyRetriever) -> None:
    first = retriever.search("cover car", "TST-COMP", "2025.1", top_k=5)
    second = retriever.search("cover car", "TST-COMP", "2025.1", top_k=5)

    assert [r.citation_id for r in first] == [r.citation_id for r in second]


@pytest.mark.parametrize(
    ("query", "top_k"),
    [("", 3), ("   ", 3), ("x" * 201, 3), ("theft", 0), ("theft", 11)],
)
def test_invalid_search_arguments_are_rejected(retriever: PolicyRetriever, query: str, top_k: int) -> None:
    with pytest.raises(ValueError):
        retriever.search(query, "TST-COMP", "2025.1", top_k=top_k)


def test_unknown_policy_version_is_not_found(retriever: PolicyRetriever) -> None:
    with pytest.raises(PolicyNotFoundError):
        retriever.search("theft", "TST-COMP", "2030.1")


# --------------------------------------------------------------------------
# Claim-driven retrieval
# --------------------------------------------------------------------------


def _claim(product: Any = "TST-COMP", version: Any = "2025.1", incident_type: Any = "theft") -> dict[str, Any]:
    return {"policy": {"product_id": product, "version": version}, "incident": {"type": incident_type}}


def test_policy_key_comes_from_the_claim() -> None:
    assert policy_key_for_claim(_claim()) == ("TST-COMP", "2025.1")


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(_claim(version=None), id="version-null"),
        pytest.param(_claim(version="2025"), id="version-malformed"),
        pytest.param(_claim(product=""), id="product-empty"),
        pytest.param({"policy": None}, id="policy-null"),
        pytest.param({}, id="policy-absent"),
    ],
)
def test_policy_key_is_never_guessed(record: dict[str, Any]) -> None:
    with pytest.raises(PolicyNotFoundError, match="no policy wording can be selected"):
        policy_key_for_claim(record)


def test_standard_queries_cover_the_incident_type_and_common_needs() -> None:
    theft = standard_queries("theft")

    assert "theft stolen car" in theft
    assert theft[-len(COMMON_QUERIES):] == list(COMMON_QUERIES)
    assert standard_queries("not-a-type") == standard_queries("other")
    assert standard_queries(None) == standard_queries("other")


def test_search_for_claim_merges_queries_without_duplicates(retriever: PolicyRetriever) -> None:
    results = retriever.search_for_claim(_claim(), queries=["theft car", "stolen car"], top_k_per_query=3)
    citation_ids = [result.citation_id for result in results]

    assert len(citation_ids) == len(set(citation_ids))
    assert citation_ids[0] == "TST-COMP@2025.1#1.1"
    assert [result.rank for result in results] == list(range(1, len(results) + 1))
    assert {result.clause.version for result in results} == {"2025.1"}
