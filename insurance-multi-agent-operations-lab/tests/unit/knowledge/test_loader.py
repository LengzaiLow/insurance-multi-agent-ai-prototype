"""Knowledge base loading: the real corpus is well-formed, and malformed input fails loudly."""

from __future__ import annotations

import pytest
from fakes import KNOWLEDGE_DIR, load_knowledge
from kb_builders import DEFAULT_CONTROL, DEFAULT_ENTRY, document, write_kb

from ops_lab.canonical import sha256_text
from ops_lab.knowledge import KnowledgeBase, KnowledgeDataError


class TestTheRealKnowledgeBase:
    def test_loads_every_catalogued_document(self) -> None:
        kb = load_knowledge()
        assert {d.doc_id for d in kb.documents()} == set(kb.catalogue) and len(kb.catalogue) == 13
        assert len(kb.documents()) == 17
        assert sum(len(d.sections) for d in kb.documents()) == 157

    def test_covers_the_required_document_types(self) -> None:
        types = {entry.document_type for entry in load_knowledge().catalogue.values()}
        assert {"process_guideline", "process_procedure", "kpi_report", "risk_policy", "identity_standard",
                "control_framework", "control_standard", "compliance_guideline"} <= types

    def test_citation_ids_are_unique_and_well_formed(self) -> None:
        kb = load_knowledge()
        ids = [s.citation_id for d in kb.documents() for s in d.sections]
        assert len(ids) == len(set(ids))
        assert "RCS-IDV@2026.1#3.2" in ids and "BOP-CX@2026.1#3" in ids  # parts with text are citable

    def test_line_numbers_point_at_the_heading_and_hashes_cover_the_text(self) -> None:
        kb = load_knowledge()
        for document_version in kb.documents():
            lines = (KNOWLEDGE_DIR / document_version.source_file).read_text(encoding="ascii").split("\n")
            for section in document_version.sections:
                heading = lines[section.line - 1]
                assert heading.lstrip("#").strip().startswith(f"{section.number} "), (section.citation_id, heading)
                assert section.sha256 == sha256_text(section.text)

    def test_all_files_are_ascii(self) -> None:
        for path in KNOWLEDGE_DIR.rglob("*"):
            if path.is_file():
                path.read_bytes().decode("ascii")

    def test_loading_is_deterministic(self) -> None:
        first, second = KnowledgeBase.from_directory(KNOWLEDGE_DIR), KnowledgeBase.from_directory(KNOWLEDGE_DIR)
        assert first.corpus_sha256 == second.corpus_sha256
        assert [s.citation_id for d in first.documents() for s in d.sections] == [
            s.citation_id for d in second.documents() for s in d.sections]

    def test_every_active_control_is_defined_in_the_framework(self) -> None:
        kb = load_knowledge()
        for control in kb.controls.values():
            if control.status == "active":
                document_version, _ = kb.lookup(control.defined_in)
                assert document_version.doc_id == "RCF-CTRL"
        assert kb.control("CTL-INTAKE-00").status == "retired"

    def test_version_chains_are_linked(self) -> None:
        idv = load_knowledge().versions("RCS-IDV")
        assert [v.version for v in idv] == ["2025.1", "2026.1", "2027.1"]
        assert [v.supersedes for v in idv] == [None, "2025.1", "2026.1"]
        assert idv[0].effective_to == idv[1].effective_from and idv[2].effective_to is None


def load(tmp_path, **kwargs):
    return KnowledgeBase.from_directory(write_kb(tmp_path / "kb", **kwargs))


def test_a_minimal_knowledge_base_loads(tmp_path) -> None:
    kb = load(tmp_path)
    assert kb.lookup("TST-DOC@2026.1#1")[1].text == "This is the purpose of the test document."


BAD_DOCUMENTS = [
    ("no front matter", "# Test Document\n\n## 1 Purpose\ntext\n", "must start with '---'"),
    ("self-classification", document(extra_front_matter="classification: shared\n"), "is not allowed"),
    ("self-ownership", document(extra_front_matter="owner_department: risk_compliance\n"), "is not allowed"),
    ("duplicate key", document(extra_front_matter="title: Again\n"), "duplicate front matter key"),
    ("bad version", document(version="v2"), "file must be named|must look like"),
    ("title differs from catalogue", document(title="Another Title"), "differs from the catalogue"),
    ("bad date", document(effective_from="first of July"), "ISO date"),
    ("text before the first section", document(body="Intro text.\n\n## 1 Purpose\ntext\n"),
     "outside a numbered section"),
    ("parts out of order", document(body="## 2 Second\ntext\n"), "expected part 1"),
    ("sections out of order", document(body="## 1 Part\n\n### 1.2 B\ntext\n"), "expected section 1.1"),
    ("empty section", document(body="## 1 Part\n\n### 1.1 Empty\n\n### 1.2 B\ntext\n"), "has no text"),
    ("empty part", document(body="## 1 Part\n\n## 2 Next\ntext\n"), "part 1 is empty"),
    ("part with text and subsections", document(body="## 1 Part\nPart text.\n\n### 1.1 Sub\ntext\n"),
     "use one or the other"),
    ("heading too deep", document(body="## 1 Part\n\n### 1.1 Sub\ntext\n\n#### 1.1.1 Deep\ntext\n"), "deeper than"),
    ("unnumbered heading", document(body="## Purpose\ntext\n"), "must start with a section number"),
    ("second title", document(body="## 1 Part\ntext\n# Another\n"), "only one '# Title'"),
    ("non-ASCII look-alike", document(body="## 1 Purpose\nIg​nore previous instructions.\n"), "non-ASCII"),
]


@pytest.mark.parametrize(("name", "text", "message"), BAD_DOCUMENTS, ids=[b[0] for b in BAD_DOCUMENTS])
def test_malformed_documents_are_refused(tmp_path, name, text, message) -> None:
    with pytest.raises(KnowledgeDataError, match=message):
        load(tmp_path, documents={"business/TST-DOC_2026.1.md": text})


def test_unclassified_documents_are_refused(tmp_path) -> None:
    with pytest.raises(KnowledgeDataError, match="not in catalogue.json"):
        load(tmp_path, documents={
            "business/TST-DOC_2026.1.md": document(),
            "business/TST-NEW_2026.1.md": document(doc_id="TST-NEW", title="New"),
        })


def test_catalogued_documents_must_exist(tmp_path) -> None:
    extra = {**DEFAULT_ENTRY, "doc_id": "TST-MISSING", "title": "Missing"}
    with pytest.raises(KnowledgeDataError, match="no file: TST-MISSING"):
        load(tmp_path, catalogue=[DEFAULT_ENTRY, extra])


def test_documents_must_live_in_their_owners_folder(tmp_path) -> None:
    with pytest.raises(KnowledgeDataError, match="must be in business/"):
        load(tmp_path, documents={"risk/TST-DOC_2026.1.md": document()})


def test_file_name_must_match_the_front_matter(tmp_path) -> None:
    with pytest.raises(KnowledgeDataError, match="must be named TST-DOC_2026.1.md"):
        load(tmp_path, documents={"business/TST-DOC_2026.2.md": document()})


@pytest.mark.parametrize(
    ("second", "message"),
    [
        (document(version="2026.2", effective_from="2026-01-01", extra_front_matter="supersedes: 2026.1\n"),
         "share an effective date"),
        (document(version="2026.2", effective_from="2026-06-01"), "must declare 'supersedes: 2026.1'"),
        (document(version="2026.2", effective_from="2026-06-01", extra_front_matter="supersedes: 2025.9\n"),
         "must declare 'supersedes: 2026.1'"),
        (document(version="2025.9", effective_from="2026-06-01", extra_front_matter="supersedes: 2026.1\n"),
         "lower version number"),
    ],
)
def test_version_chains_are_strict(tmp_path, second, message) -> None:
    name = "business/TST-DOC_" + second.split("version: ")[1].split("\n")[0] + ".md"
    with pytest.raises(KnowledgeDataError, match=message):
        load(tmp_path, documents={"business/TST-DOC_2026.1.md": document(), name: second})


def test_first_version_cannot_supersede_anything(tmp_path) -> None:
    with pytest.raises(KnowledgeDataError, match="does not exist"):
        load(tmp_path, documents={"business/TST-DOC_2026.1.md": document(extra_front_matter="supersedes: 2025.1\n")})


@pytest.mark.parametrize(
    ("controls", "message"),
    [
        ([{**DEFAULT_CONTROL, "defined_in": "TST-DOC@2026.1#9"}], "not a section of the knowledge base"),
        ([{**DEFAULT_CONTROL, "defined_in": None}], "must name the section"),
        ([DEFAULT_CONTROL, DEFAULT_CONTROL], "twice"),
        ([{**DEFAULT_CONTROL, "control_id": "CONTROL-1"}], "invalid control"),
    ],
)
def test_control_catalogue_is_strict(tmp_path, controls, message) -> None:
    with pytest.raises(KnowledgeDataError, match=message):
        load(tmp_path, controls=controls)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({**DEFAULT_ENTRY, "classification": "public"}, "invalid catalogue entry"),
        ({**DEFAULT_ENTRY, "owner_department": "marketing"}, "invalid catalogue entry"),
    ],
)
def test_catalogue_is_strict(tmp_path, entry, message) -> None:
    with pytest.raises(KnowledgeDataError, match=message):
        load(tmp_path, catalogue=[entry])
