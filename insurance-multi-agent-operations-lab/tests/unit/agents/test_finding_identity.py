"""The conservative finding-identity guard used across Risk repair drafts (M7)."""

from __future__ import annotations

import pytest

from ops_lab.agents.base import problem_code
from ops_lab.agents.finding_identity import key_ledger, same_finding, signature, valid_key

KEEP = ("Keep each of these keys with its finding (the continuing part of a split keeps its key), give each new "
        "finding an unused key such as")
POLICE = signature("Theft claims without a timely police report",
                   "Deferring the police report number removes an early fraud indicator for theft claims.",
                   ["CHG-2"], ["CTL-FRAUD-02"])


class TestKeys:
    @pytest.mark.parametrize("key", ["F1", "F12", "F-3", "Risk_4", "K", "A" * 16])
    def test_short_labels_are_valid(self, key) -> None:
        assert valid_key(key)

    @pytest.mark.parametrize("key", ["", "1F", "F 1", "F1.", "A" * 17, "finding about police reports"])
    def test_anything_else_is_not(self, key) -> None:
        assert not valid_key(key)


class TestSameFinding:
    def test_unchanged(self) -> None:
        assert same_finding(POLICE, POLICE)

    def test_a_corrected_control_keeps_identity(self) -> None:
        corrected = signature(POLICE.title, "Fraud screening loses the police report number.", ["CHG-2"], ["CTL-INTAKE-01"])
        assert same_finding(POLICE, corrected)

    def test_a_split_that_keeps_one_of_the_changes_keeps_identity(self) -> None:
        grouped = signature(POLICE.title, "d", ["CHG-1", "CHG-2"], ["CTL-FRAUD-02"])
        assert same_finding(grouped, signature(POLICE.title, "d", ["CHG-2"], ["CTL-FRAUD-02"]))

    def test_a_lightly_reworded_title_keeps_identity(self) -> None:
        reworded = signature("Theft claims lodged without a timely police report number", "d", ["CHG-2"], ["CTL-FRAUD-02"])
        assert same_finding(POLICE, reworded)

    def test_a_new_title_with_the_same_subject_and_control_keeps_identity(self) -> None:
        retitled = signature("Fraud indicator lost at lodgement", POLICE.title + ". " + "Deferring the police report "
                             "number removes an early fraud indicator for theft claims.", ["CHG-2"], ["CTL-FRAUD-02"])
        assert same_finding(POLICE, retitled)

    def test_a_different_change_is_a_different_finding(self) -> None:
        assert not same_finding(POLICE, signature(POLICE.title, "d", ["CHG-5"], ["CTL-FRAUD-02"]))

    def test_a_different_risk_on_the_same_change_is_a_different_finding(self) -> None:
        identity = signature("Existing customers are not re-verified", "Account takeover could be used to lodge "
                             "claims in another customer's name.", ["CHG-2"], ["CTL-INTAKE-01"])
        assert not same_finding(POLICE, identity)

    def test_sharing_the_change_and_the_control_is_not_enough(self) -> None:
        # One change can carry two different risks under one control.
        other = signature("Weekend lodgements bypass manual review", "Claims lodged at weekends skip the duty "
                          "officer's review queue.", ["CHG-2"], ["CTL-FRAUD-02"])
        assert not same_finding(POLICE, other)

    def test_generic_shared_wording_is_not_enough(self) -> None:
        # Both titles end "may weaken fraud detection for theft claims"; the subjects differ.
        a = signature("Making the police report number optional may weaken fraud detection for theft claims", "x",
                      ["CHG-2"], ["CTL-FRAUD-02"])
        b = signature("Reduction of form fields may weaken fraud detection for theft claims", "y", ["CHG-2"],
                      ["CTL-FRAUD-02"])
        assert not same_finding(a, b)

    def test_a_new_title_with_the_same_description_but_another_control_is_not_enough(self) -> None:
        moved = signature("Fraud indicator lost at lodgement", "Deferring the police report number removes an early "
                          "fraud indicator for theft claims.", ["CHG-2"], ["CTL-INTAKE-01"])
        assert not same_finding(POLICE, moved)


class TestKeyLedger:
    """The mapping appended to repairs that split, remove or re-key findings (built from the run's history)."""

    def test_it_lists_each_key_with_its_finding_and_an_unused_key(self) -> None:
        history = {"F1": signature("A very long title that keeps going well past forty characters", "d",
                                   ["CHG-2", "CHG-1"], ["CTL-A"]),
                   "F2": signature("Photo evidence", "d", ["CHG-3"], ["CTL-B"])}
        assert key_ledger(history, ["F1", "F2", "F3"]) == (
            "Keys in use: F1 = 'A very long title that keeps going well' (CHG-1, CHG-2); F2 = 'Photo evidence' "
            "(CHG-3). Keep each of these keys with its finding (the continuing part of a split keeps its key), give "
            "each new finding an unused key such as F4, and never renumber")

    def test_changes_are_listed_in_order_whatever_the_set_order(self) -> None:
        # Signatures hold changes as a set, whose order depends on the process's hash seed: six changes make
        # an accidentally sorted order (and so a test that passes without sorting) unlikely (1 in 720).
        changes = ["CHG-4", "CHG-6", "CHG-1", "CHG-5", "CHG-3", "CHG-2"]
        ledger = key_ledger({"F1": signature("Grouped", "d", changes, ["CTL-A"])}, ["F1"])
        assert "F1 = 'Grouped' (CHG-1, CHG-2, CHG-3, CHG-4, CHG-5, CHG-6)." in ledger

    def test_the_suggested_key_is_unused_in_the_history_and_the_draft(self) -> None:
        history = {"F1": POLICE, "F3": POLICE}
        assert "such as F2," in key_ledger(history, ["F1", "F3"])
        assert "such as F4," in key_ledger(history, ["F1", "F2", "F3"])

    def test_it_is_capped(self) -> None:
        history = {f"F{n}": signature(f"Finding {n}", "d", ["CHG-1"], ["CTL-A"]) for n in range(1, 16)}
        ledger = key_ledger(history, list(history))
        assert "F12 = " in ledger and "F13 = " not in ledger and "such as F16," in ledger

    def test_a_ledger_never_changes_a_problem_code(self) -> None:
        core = "findings[1] 'x': every control_effect is not_weakened (CHG-1/CTL-A), so this finding reports no weakened"
        ledger = key_ledger({"F1": signature("finding key reuses finding key citations control_effects", "d",
                                             ["CHG-1"], ["CTL-A"])}, ["F1"])
        assert problem_code(f"{core}. {ledger}") == problem_code(core) == "effects_all_not_weakened"

    # ------------------------------------------------------------------ stage 2c: never contradict a removal

    HISTORY = {"F1": signature("Police report", "d", ["CHG-2"], ["CTL-A"]),
               "F2": signature("Identity", "d", ["CHG-4"], ["CTL-B"]),
               "F3": signature("Acknowledgement", "d", ["CHG-5"], [])}

    def test_a_key_being_removed_is_retired_not_kept(self) -> None:
        assert key_ledger(self.HISTORY, ["F1", "F2", "F3"], retire={"F3": "remove"}) == (
            "Keys in use: F1 = 'Police report' (CHG-2); F2 = 'Identity' (CHG-4). Keep each of these keys with its "
            "finding (the continuing part of a split keeps its key), give each new finding an unused key such as F4, "
            "and never renumber. Retire F3: never reuse it for another finding")

    def test_a_key_to_correct_or_remove_is_not_kept_either(self) -> None:
        ledger = key_ledger(self.HISTORY, ["F1", "F2", "F3"], retire={"F3": "pending"})
        assert "F3 = " not in ledger
        assert ledger.endswith("and never renumber. F3 stays only if corrected as asked above; if removed, never "
                               "reuse it")

    def test_several_keys_read_in_the_plural(self) -> None:
        ledger = key_ledger(self.HISTORY, ["F1", "F2", "F3"], retire={"F3": "remove", "F2": "remove"})
        assert "Retire F2, F3: never reuse them for another finding" in ledger
        ledger = key_ledger(self.HISTORY, ["F1", "F2", "F3"], retire={"F3": "pending", "F2": "pending"})
        assert "F2, F3 stay only if corrected as asked above; if removed, never reuse them" in ledger

    def test_a_finding_no_longer_in_the_draft_is_reserved_not_kept(self) -> None:
        # A later repair must not ask the model to keep a finding that an earlier repair had it remove.
        ledger = key_ledger(self.HISTORY, ["F1", "F2"])
        assert "F3 = " not in ledger.split(KEEP)[0]
        assert ledger.endswith("Reserved for earlier findings, never to be reused for another finding: "
                               "F3 = 'Acknowledgement' (CHG-5)")

    def test_a_key_given_to_another_finding_is_reserved_for_its_first_finding(self) -> None:
        ledger = key_ledger(self.HISTORY, ["F1", "F2", "F3"], current=["F1", "F2"])  # F3 failed the guard
        assert "F3 = " not in ledger.split(KEEP)[0] and "such as F4," in ledger
        assert "never to be reused for another finding: F3 = 'Acknowledgement' (CHG-5)" in ledger

    def test_nothing_left_to_keep(self) -> None:
        assert key_ledger({"F1": POLICE}, ["F1"], retire={"F1": "remove"}) == (
            "Keys in use: no key to keep. Give each new finding an unused key such as F2. Retire F1: never reuse it "
            "for another finding")

    def test_kept_and_reserved_entries_share_the_cap(self) -> None:
        history = {f"F{n}": signature(f"Finding {n}", "d", ["CHG-1"], ["CTL-A"]) for n in range(1, 16)}
        ledger = key_ledger(history, [f"F{n}" for n in range(1, 11)])
        assert "F10 = " in ledger and "F11 = 'Finding 11'" in ledger and "F12 = 'Finding 12'" in ledger
        assert "F13 = " not in ledger and "such as F16," in ledger

    def test_retired_and_reserved_titles_are_screened_or_omitted(self) -> None:
        ledger = key_ledger(self.HISTORY, ["F1", "F3"], retire={"F3": "remove"}, screen=lambda title: "WITHHELD")
        assert "Acknowledgement" not in ledger and "Identity" not in ledger and ledger.count("WITHHELD") == 2
