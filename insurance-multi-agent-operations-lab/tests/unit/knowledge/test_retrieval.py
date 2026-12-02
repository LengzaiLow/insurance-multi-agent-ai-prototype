"""Retrieval relevance, determinism, query validation, filters, budgets and versioning."""

from __future__ import annotations

import json
from datetime import date

import pytest
from fakes import KNOWLEDGE_DIR, load_knowledge
from pydantic import ValidationError

from ops_lab.contracts import BUSINESS_AGENT, RISK_AGENT, AgentPrincipal
from ops_lab.knowledge import InvalidQuery, KnowledgeBase, PassageNotFound, RetrievalBudgetExceeded

TODAY = date(2026, 11, 12)
EXAMPLES = json.loads((KNOWLEDGE_DIR / "example_queries.json").read_text(encoding="utf-8"))


def session(agent=BUSINESS_AGENT, as_of=TODAY, **kwargs):
    return load_knowledge().open_session(agent, as_of=as_of, **kwargs)


# ---------------------------------------------------------------------- relevance


@pytest.mark.parametrize("example", EXAMPLES["queries"], ids=[q["id"] for q in EXAMPLES["queries"]])
def test_example_queries_find_the_expected_passages(example) -> None:
    as_of = date.fromisoformat(example.get("as_of", EXAMPLES["default_as_of"]))
    k = example.get("k", EXAMPLES["default_k"])
    results = load_knowledge().open_session(AgentPrincipal(agent_id=example["agent"]), as_of=as_of).search(
        example["query"], top_k=5)
    top_k = [p.citation_id for p in results][:k]
    for expected in example["expected_in_top_k"]:
        assert expected in top_k, f"{example['id']}: {expected} not in top {k}: {top_k}"
    for excluded in example.get("must_not_return_docs", []):
        assert all(p.doc_id != excluded for p in results), f"{example['id']}: {excluded} leaked into results"


def test_every_result_carries_a_verifiable_citation() -> None:
    kb = load_knowledge()
    for passage in session(RISK_AGENT).search("identity verification existing customers", top_k=10):
        document_version, section = kb.lookup(passage.citation_id)
        assert passage.citation_id == f"{passage.doc_id}@{passage.version}#{passage.section}"
        assert passage.sha256 == section.sha256
        assert document_version.is_effective(TODAY)
        assert passage.matched_terms, "every hit explains why it matched"


def test_results_are_ranked_and_scored() -> None:
    results = session().search("online claim form abandonment", top_k=5)
    assert [p.rank for p in results] == [1, 2, 3, 4, 5]
    assert [p.score for p in results] == sorted((p.score for p in results), reverse=True)


# ---------------------------------------------------------------------- determinism


def test_same_query_same_results_across_sessions_and_loads() -> None:
    query = "police report number theft claims"
    first = [(p.citation_id, p.score) for p in session(RISK_AGENT).search(query, top_k=8)]
    again = [(p.citation_id, p.score) for p in session(RISK_AGENT).search(query, top_k=8)]
    fresh = KnowledgeBase.from_directory(KNOWLEDGE_DIR).open_session(RISK_AGENT, as_of=TODAY)
    assert first == again == [(p.citation_id, p.score) for p in fresh.search(query, top_k=8)]


def test_no_match_returns_nothing() -> None:
    assert session().search("xylophone quasar") == []
    assert session().search("the and of") == []  # only stopwords


# ---------------------------------------------------------------------- validation, filters, budgets


@pytest.mark.parametrize(("query", "top_k", "code"), [
    ("", 5, "empty_query"), ("   ", 5, "empty_query"), ("x" * 301, 5, "query_too_long"),
    ("claims", 0, "bad_top_k"), ("claims", 11, "bad_top_k"),
])
def test_invalid_queries(query, top_k, code) -> None:
    with pytest.raises(InvalidQuery) as error:
        session().search(query, top_k=top_k)
    assert error.value.code == code


def test_filters_by_document_and_type() -> None:
    by_doc = session().search("identity verification", doc_ids=["BOP-INTAKE"], top_k=10)
    assert by_doc and {p.doc_id for p in by_doc} == {"BOP-INTAKE"}
    by_type = session().search("abandonment", document_types=["kpi_report"], top_k=10)
    assert by_type and {p.document_type for p in by_type} == {"kpi_report"}
    # Filters can only narrow what the agent may see, never widen it.
    assert session().search("police report theft", doc_ids=["RCS-FRAUD"]) == []


def test_search_and_read_budgets() -> None:
    limited = session(max_searches=2, max_reads=1)
    limited.search("claims")
    limited.search("claims")
    with pytest.raises(RetrievalBudgetExceeded):
        limited.search("claims")
    limited.get_section("BOP-INTAKE@2026.1#3.1")
    with pytest.raises(RetrievalBudgetExceeded):
        limited.get_section("BOP-INTAKE@2026.1#3.2")


def test_passages_are_immutable() -> None:
    passage = session().get_section("BOP-INTAKE@2026.1#3.3")
    with pytest.raises(ValidationError):
        passage.text = "The police report number is optional."  # type: ignore[misc]


# ---------------------------------------------------------------------- versioning


@pytest.mark.parametrize(("as_of", "version"), [
    (date(2024, 12, 31), None), (date(2025, 1, 1), "2025.1"), (date(2026, 6, 30), "2025.1"),
    (date(2026, 7, 1), "2026.1"), (date(2026, 12, 31), "2026.1"), (date(2027, 1, 1), "2027.1"),
])
def test_exactly_one_version_is_in_force(as_of, version) -> None:
    found = load_knowledge().effective_version("RCS-IDV", as_of)
    assert (found.version if found else None) == version


def test_search_never_mixes_versions_of_one_document() -> None:
    for as_of in (date(2025, 10, 1), TODAY, date(2027, 2, 1)):
        results = session(RISK_AGENT, as_of=as_of).search("identity verification existing customers", top_k=10)
        versions = {}
        for passage in results:
            versions.setdefault(passage.doc_id, set()).add(passage.version)
        assert all(len(v) == 1 for v in versions.values()), versions


def test_content_follows_the_version_in_force() -> None:
    old = session(as_of=date(2025, 10, 1)).search("acknowledgement time after a claim is lodged", top_k=1)[0]
    new = session(as_of=TODAY).search("acknowledgement time after a claim is lodged", top_k=1)[0]
    assert (old.citation_id, new.citation_id) == ("BOP-INTAKE@2025.1#6.1", "BOP-INTAKE@2026.1#6.1")
    assert "two business days" in old.text and "one business day" in new.text


@pytest.mark.parametrize(("citation", "hint"), [
    ("RCS-IDV@2025.1#3.2", "the version in force is 2026.1"),  # superseded
    ("RCS-IDV@2027.1#3.2", "the version in force is 2026.1"),  # approved but not yet in force
])
def test_versions_not_in_force_cannot_be_read(citation, hint) -> None:
    with pytest.raises(PassageNotFound) as error:
        session().get_section(citation)
    assert error.value.code == "not_effective" and hint in error.value.message


def test_documents_appear_only_once_they_take_effect() -> None:
    before = {d.doc_id for d in session(as_of=date(2026, 10, 1)).list_documents()}
    after = {d.doc_id for d in session(as_of=TODAY).list_documents()}
    assert "BOP-METRICS" not in before and "BOP-METRICS" in after  # effective 2026-10-15
