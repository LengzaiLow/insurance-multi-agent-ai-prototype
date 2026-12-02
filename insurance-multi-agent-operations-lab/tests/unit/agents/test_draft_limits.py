"""No silent truncation in the draft layer (independent review, M7).

Before the fix, drafts silently kept only the first items of many lists: 8 findings (the contract
holds 20), 8 no-finding records (10), 6 affected changes per finding (10), 10 consolidation
responses (one per finding, up to 20) and others. A finding beyond the cut vanished without
notice. Lists are now kept whole up to the stored contract's limit and rejected explicitly
beyond it, and the JSON schema sent to the model carries no list limits, so constrained decoding
cannot cut a list off either.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ops_lab.agents.drafts import AnalysisDraft, ConsolidationDraft, FindingDraft, NoFindingDraft, RiskDraft


def finding(**overrides) -> dict:
    data = {"key": "F1", "title": "t", "description": "d", "change_id": "CHG-1", "control_ids": ["CTL-FRAUD-02"],
            "citations": ["RCS-FRAUD@2026.1#4.2"], "severity": "medium", "severity_rationale": "r",
            "control_effects": [{"control_id": "CTL-FRAUD-02", "effect": "partly_weakened", "basis": "inferred",
                                 "rationale": "r", "citations": ["RCS-FRAUD@2026.1#4.2"]}]}
    return {**data, **overrides}


def no_finding(n: int) -> dict:
    return {"change_id": f"CHG-{n}", "reason": "r", "citations": ["RCS-FRAUD@2026.1#4.2"]}


class TestListsAreKeptWhole:
    def test_nine_findings_are_all_kept(self) -> None:
        nine = [finding(key=f"F{n}", title=f"F{n}") for n in range(9)]
        draft = RiskDraft.model_validate({"evidence_sufficient": True, "findings": nine})
        assert [f.title for f in draft.findings] == [f"F{n}" for n in range(9)]  # before: F8 silently dropped

    def test_a_finding_keeps_all_its_controls_up_to_the_contract_limit(self) -> None:
        controls = [f"CTL-FRAUD-0{n}" for n in range(1, 7)]
        assert FindingDraft.model_validate(finding(control_ids=controls)).control_ids == controls

    def test_nine_no_finding_records_are_all_kept(self) -> None:
        draft = RiskDraft.model_validate({"evidence_sufficient": True,
                                          "changes_without_findings": [no_finding(n) for n in range(1, 10)]})
        assert len(draft.changes_without_findings) == 9

    def test_a_consolidation_answers_more_than_ten_findings(self) -> None:
        draft = ConsolidationDraft.model_validate({
            "summary": "s", "decision_requested": "d",
            "finding_responses": [{"finding_id": f"RF-{n}", "response": "r"} for n in range(1, 13)]})
        assert len(draft.finding_responses) == 12  # before: RF-11 and RF-12 dropped, so never answered

    def test_ids_are_still_normalised(self) -> None:
        assert FindingDraft.model_validate(finding(control_ids=[" CTL-FRAUD-02 "])).control_ids == ["CTL-FRAUD-02"]


class TestOverLongListsAreRejectedExplicitly:
    @pytest.mark.parametrize(("model", "data", "field", "limit"), [
        (RiskDraft, {"evidence_sufficient": True, "findings": [finding()] * 21}, "findings", 20),
        (RiskDraft, {"evidence_sufficient": True, "changes_without_findings": [no_finding(1)] * 11},
         "changes_without_findings", 10),
        (FindingDraft, finding(control_ids=["CTL-FRAUD-02"] * 7), "control_ids", 6),
        (FindingDraft, finding(citations=["RCS-FRAUD@2026.1#4.2"] * 7), "citations", 6),
        (NoFindingDraft, {**no_finding(1), "citations": ["RCS-FRAUD@2026.1#4.2"] * 5}, "citations", 4),
        (AnalysisDraft, {"summary": "s", "consultation_questions": [{"question": "q"}] * 5}, "consultation_questions", 4),
        (ConsolidationDraft, {"summary": "s", "decision_requested": "d",
                              "finding_responses": [{"finding_id": "RF-1", "response": "r"}] * 21}, "finding_responses", 20),
    ])
    def test_beyond_the_contract_limit(self, model, data, field, limit) -> None:
        with pytest.raises(ValidationError) as raised:
            model.model_validate(data)
        (error,) = raised.value.errors(include_input=False, include_url=False)
        assert error["loc"][-1] == field
        assert f"at most {limit} items are supported here" in error["msg"] and "nothing is dropped silently" in error["msg"]


class TestTheModelContractIsUnchanged:
    @pytest.mark.parametrize("model", [AnalysisDraft, RiskDraft, ConsolidationDraft])
    def test_no_list_limits_in_the_schema_sent_to_the_model(self, model) -> None:
        # A maxItems here would let constrained decoding cut a list off silently at generation time.
        assert '"maxItems"' not in str(model.model_json_schema()).replace("'", '"')


class TestOneChangePerFinding:
    """Stage 2B: a draft finding concerns exactly one change; grouped forms are refused, never narrowed."""

    def test_a_finding_has_one_change(self) -> None:
        assert FindingDraft.model_validate(finding()).change_id == "CHG-1"

    @pytest.mark.parametrize("data", [
        {k: v for k, v in finding().items() if k != "change_id"} | {"affected_change_ids": ["CHG-1", "CHG-2"]},
        finding(affected_change_ids=["CHG-1"]),  # even alongside change_id
        finding(change_id=["CHG-1", "CHG-2"]),
        {k: v for k, v in finding().items() if k != "change_id"},
    ], ids=["grouped", "extra-list", "list-in-change_id", "missing"])
    def test_anything_but_one_change_is_refused(self, data) -> None:
        with pytest.raises(ValidationError):
            FindingDraft.model_validate(data)

    def test_an_effect_naming_another_change_is_refused_and_its_own_is_accepted(self) -> None:
        other = finding(control_effects=[{**finding()["control_effects"][0], "change_id": "CHG-2"}])
        with pytest.raises(ValidationError, match="an effect cannot name another change"):
            FindingDraft.model_validate(other)
        own = finding(control_effects=[{**finding()["control_effects"][0], "change_id": " CHG-1 "}])
        assert FindingDraft.model_validate(own).control_effects[0].control_id == "CTL-FRAUD-02"

