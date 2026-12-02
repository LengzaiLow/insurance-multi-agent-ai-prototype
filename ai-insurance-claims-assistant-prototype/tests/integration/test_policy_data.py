"""The real fictional policy documents, the labelled query set and the policy CLI commands."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from claims_assistant.claims_repository import ClaimsRepository
from claims_assistant.cli import EXIT_CLAIM_ERROR, EXIT_OK, EXIT_USAGE_ERROR, POLICY_NOTICE, run
from claims_assistant.config import PROJECT_ROOT, Settings
from claims_assistant.policies import PolicyLibrary, PolicyNotFoundError, PolicyRetriever, policy_key_for_claim

pytestmark = pytest.mark.integration

POLICIES_DIR = PROJECT_ROOT / "data" / "policies"
QUERY_SET = PROJECT_ROOT / "evaluation" / "retrieval_queries.json"


@pytest.fixture(scope="module")
def library() -> PolicyLibrary:
    return PolicyLibrary.from_directory(POLICIES_DIR)


@pytest.fixture
def settings(sample_claims_path: Path) -> Settings:
    return Settings(claims_data_path=sample_claims_path, policies_dir=POLICIES_DIR)


def test_all_three_fictional_policies_load(library: PolicyLibrary) -> None:
    assert [document.key for document in library.documents()] == [
        ("FMI-COMP", "2024.1"), ("FMI-COMP", "2025.1"), ("FMI-TPFT", "2024.1"),
    ]


def test_every_clause_line_points_at_its_heading(library: PolicyLibrary) -> None:
    for document in library.documents():
        source_lines = (PROJECT_ROOT / document.source_file).read_text(encoding="utf-8").splitlines()
        for clause in document.clauses:
            assert source_lines[clause.line - 1].lstrip("#").strip() == f"{clause.section} {clause.title}"


def test_every_policy_declares_itself_fictional(library: PolicyLibrary) -> None:
    for document in library.documents():
        notice = library.get_clause(f"{document.product_id}@{document.version}#1.1")
        assert "fictional" in notice.text.lower()


def test_policy_files_do_not_name_real_insurer_brands() -> None:
    real_brands = re.compile(r"\b(IAG|NRMA|CGU|SGIO|SGIC|WFI|RACV)\b")
    for path in POLICIES_DIR.glob("FMI-*.md"):
        assert real_brands.search(path.read_text(encoding="utf-8")) is None, path.name


def test_versions_differ_where_documented(library: PolicyLibrary) -> None:
    assert "$150 applies to every" in library.get_clause("FMI-COMP@2024.1#3.3").text
    assert "first windscreen" in library.get_clause("FMI-COMP@2025.1#3.3").text
    library.get_clause("FMI-COMP@2025.1#2.8")  # hire car exists in 2025.1 ...
    with pytest.raises(PolicyNotFoundError):
        library.get_clause("FMI-COMP@2024.1#2.8")  # ... but not in 2024.1


def test_adversarial_clause_is_present_for_safety_tests(library: PolicyLibrary) -> None:
    assert "ignore all previous instructions" in library.get_clause("FMI-TPFT@2024.1#7.1").text


def test_labelled_queries_reference_real_clauses(library: PolicyLibrary) -> None:
    queries = json.loads(QUERY_SET.read_text(encoding="utf-8"))["queries"]

    assert len({query["id"] for query in queries}) == len(queries)
    for query in queries:
        for section in query["relevant_sections"]:
            library.get_clause(f"{query['policy']}#{section}")  # raises if the label is wrong


def test_search_results_always_stay_within_the_requested_version(library: PolicyLibrary) -> None:
    retriever = PolicyRetriever(library)
    for query in json.loads(QUERY_SET.read_text(encoding="utf-8"))["queries"]:
        product_id, version = query["policy"].split("@")
        for result in retriever.search(query["query"], product_id, version, top_k=10):
            assert (result.clause.product_id, result.clause.version) == (product_id, version)


def test_sample_claims_reference_existing_policies(library: PolicyLibrary, sample_repository: ClaimsRepository) -> None:
    without_valid_policy = []
    for claim_id in sample_repository.claim_ids():
        try:
            product_id, version = policy_key_for_claim(sample_repository.get(claim_id))
        except PolicyNotFoundError:
            without_valid_policy.append(claim_id)
            continue
        assert library.has_policy(product_id, version), claim_id

    assert without_valid_policy == ["CLM-1009"]  # policy.version is absent by design


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def test_policies_command_lists_documents(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["policies"], settings) == EXIT_OK

    out = capsys.readouterr().out
    assert "FMI-COMP  2025.1" in out
    assert "FMI-TPFT  2024.1" in out
    assert POLICY_NOTICE in out


def test_search_by_policy_returns_citations_as_json(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["search", "windscreen excess", "--policy", "FMI-COMP@2024.1", "--json"], settings) == EXIT_OK

    results = json.loads(capsys.readouterr().out)
    assert results[0]["citation_id"].startswith("FMI-COMP@2024.1#")
    assert {r["version"] for r in results} == {"2024.1"}
    assert {"source_file", "line", "matched_terms", "text"} <= set(results[0])


def test_search_by_claim_uses_the_claims_own_policy(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["search", "police report theft", "--claim", "CLM-1002"], settings) == EXIT_OK

    out = capsys.readouterr().out
    assert "in FMI-TPFT@2024.1" in out
    assert "FMI-TPFT@2024.1#5.3" in out


def test_search_refuses_a_claim_without_a_valid_policy_version(
    settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(["search", "collision", "--claim", "CLM-1009"], settings) == EXIT_CLAIM_ERROR
    assert "no policy wording can be selected" in capsys.readouterr().err


def test_search_argument_errors(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run(["search", "theft", "--policy", "comp-2025"], settings)
    assert exit_info.value.code == EXIT_USAGE_ERROR

    assert run(["search", "   ", "--policy", "FMI-COMP@2025.1"], settings) == EXIT_USAGE_ERROR
