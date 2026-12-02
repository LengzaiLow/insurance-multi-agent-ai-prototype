"""M7 control provenance (independent review H2): looked up, shown, named and catalogue metadata kept apart.

Before the fix, validating an output added every control it named to ``controls_checked``, so
the retrieval record (shown as "Controls looked up") and the repair-prompt control hints treated
validation as if the model had looked the control up. The session also stored full sections for
search hits the model saw only as previews, or never received when the toolbox dropped them.
"""

from __future__ import annotations

import json
from datetime import date

from fakes import load_knowledge
from kb_builders import document, write_kb

from ops_lab.agents.knowledge_tools import PREVIEW_CHARS, knowledge_toolbox
from ops_lab.contracts import RISK_AGENT
from ops_lab.contracts.evidence import RetrievalRecord
from ops_lab.knowledge import KnowledgeBase

TODAY = date(2026, 11, 12)
DEFINES_FRAUD_04 = "RCF-CTRL@2026.1#5.3"


def risk_session(kb=None):
    return (kb or load_knowledge()).open_session(RISK_AGENT, as_of=TODAY, workflow_id="WF-0001", revision=1,
                                                 step_state="risk_consultation")


def toolbox(session, max_result_chars: int = 6000):
    return knowledge_toolbox(session, include_controls=True, max_calls=10, max_result_chars=max_result_chars)


class TestControlLookupProvenance:
    def test_validating_an_output_never_records_a_lookup(self) -> None:
        session = risk_session()
        assert session.verify_controls(["CTL-PRIV-01", "CTL-FRAUD-02"]) == []
        record = session.to_record()
        assert record.controls_checked == ()  # before the fix: ("CTL-PRIV-01", "CTL-FRAUD-02")
        assert record.controls_named == ("CTL-PRIV-01", "CTL-FRAUD-02")
        assert session.control_ids_seen() == ()  # never offered to the model as "from your tool results"

    def test_a_real_lookup_is_recorded_as_one(self) -> None:
        session = risk_session()
        json.loads(toolbox(session).execute("get_control_information", {"control_id": "CTL-FRAUD-02"}))
        record = session.to_record()
        assert (record.controls_checked, record.controls_named) == (("CTL-FRAUD-02",), ())
        assert session.control_ids_seen() == ("CTL-FRAUD-02",)

    def test_catalogue_metadata_read_by_code_is_not_model_activity(self) -> None:
        session = risk_session()
        assert session.catalogue_control("CTL-INTAKE-01").key_control is True
        record = session.to_record()
        assert (record.controls_checked, record.controls_named, session.control_ids_seen()) == ((), (), ())

    def test_unknown_and_retired_controls_are_still_refused_by_the_catalogue(self) -> None:
        session = risk_session()
        problems = {p.citation_id: p.code for p in session.verify_controls(["CTL-MADEUP-99", "CTL-INTAKE-00"])}
        assert problems == {"CTL-MADEUP-99": "unknown_control", "CTL-INTAKE-00": "retired_control"}
        assert session.to_record().controls_named == ()


class TestWhatTheModelWasShown:
    def test_a_section_read_through_the_tools_is_fully_shown(self) -> None:
        session = risk_session()
        toolbox(session).execute("get_knowledge_section", {"citation_id": DEFINES_FRAUD_04})
        assert session.exposure(DEFINES_FRAUD_04) == "full"
        record = session.to_record()
        assert [(p.citation_id, p.exposure) for p in record.passages] == [(DEFINES_FRAUD_04, "full")]
        assert record.control_definitions_shown == ("CTL-FRAUD-04",)
        assert record.controls_checked == ()  # seeing a definition is not a catalogue lookup

    def test_a_search_hit_dropped_for_size_is_stored_but_not_shown(self) -> None:
        session = risk_session()
        result = json.loads(toolbox(session, max_result_chars=1500).execute(
            "search_knowledge", {"query": "claim lodgement identity verification existing customers", "top_k": 5}))
        delivered = {item["citation_id"] for item in result["results"]}
        assert delivered and result["omitted_results"] >= 1
        exposures = {cid: session.exposure(cid) for cid in session.retrieved}
        assert {cid for cid, e in exposures.items() if e == "full"} == delivered
        assert sum(e == "not_shown" for e in exposures.values()) == result["omitted_results"]
        # Hints come only from what was delivered (titles and shown text), never from dropped hits.
        shown_text = " ".join(f"{session.retrieved[c].section_title} {session.retrieved[c].text}" for c in delivered)
        assert all(control_id in shown_text for control_id in session.control_ids_seen())

    def test_a_failed_tool_call_records_nothing(self) -> None:
        session = risk_session()
        toolbox(session).execute("get_knowledge_section", {"citation_id": "RCF-CTRL@2026.1#9.9"})
        assert session.retrieved == {} and session.to_record().passages == ()


class TestCutPreviews:
    """No section the Risk Agent can read today is longer than a preview, so a throwaway corpus is used."""

    def test_a_cut_preview_is_partial_and_hides_later_control_ids(self, tmp_path) -> None:
        filler = "This sentence describes the purpose of the test document in some detail. " * 12
        body = f"## 1 Purpose\n{filler}The CTL-TEST-01 control is defined here.\n"
        kb = KnowledgeBase.from_directory(write_kb(tmp_path / "kb", documents={
            "business/TST-DOC_2026.1.md": document(body=body)}))
        session = risk_session(kb)
        assert len(kb.lookup("TST-DOC@2026.1#1")[1].clean_text) > PREVIEW_CHARS
        box = toolbox(session)
        box.execute("search_knowledge", {"query": "purpose of the test document"})
        assert session.exposure("TST-DOC@2026.1#1") == "partial"
        assert session.control_definitions_shown() == ()
        assert "CTL-TEST-01" not in session.control_ids_seen()  # it lies beyond what the preview showed
        box.execute("get_knowledge_section", {"citation_id": "TST-DOC@2026.1#1"})
        assert session.exposure("TST-DOC@2026.1#1") == "full"
        assert session.control_definitions_shown() == ("CTL-TEST-01",)
        assert "CTL-TEST-01" in session.control_ids_seen()


class TestStoredRecords:
    def test_retrieval_records_written_before_the_fix_still_parse(self) -> None:
        session = risk_session()
        toolbox(session).execute("get_knowledge_section", {"citation_id": DEFINES_FRAUD_04})
        data = session.to_record().model_dump(mode="json")
        del data["controls_named"], data["control_definitions_shown"]
        for passage in data["passages"]:
            del passage["exposure"]
        old = RetrievalRecord.model_validate(data)
        assert old.controls_named == () and old.control_definitions_shown == ()
        assert {p.exposure for p in old.passages} == {None}
