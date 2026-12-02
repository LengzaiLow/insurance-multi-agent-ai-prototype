"""Unit tests for the M5 portal building blocks and the application-layer additions they use."""

from __future__ import annotations

import html
import re
import threading
import time

import pytest
from fakes import KNOWLEDGE_DIR, STAFF_PATH, load_knowledge

from ops_lab.app import InputError, acting_as
from ops_lab.app.access import AccessRefusedError, department_of, read_section
from ops_lab.app.explain import STATE_EXPLANATIONS, explain_state
from ops_lab.app.proposals import parse_proposal, sample_proposals
from ops_lab.app.runner import RunnerLock, runner_busy, runner_command
from ops_lab.portals import __main__ as launcher
from ops_lab.portals.business import proposal_data, proposal_fields
from ops_lab.portals.risk import CHECKLIST, MATERIAL, checklist_summary
from ops_lab.portals.ui import WORD_JOINER, ActionGuard, clean, esc
from ops_lab.portals.ui import code as code_span
from ops_lab.staff import StaffDirectory
from ops_lab.workflows import PROCESS_CHANGE_DEFINITION as D


@pytest.fixture(scope="module")
def staff() -> StaffDirectory:
    return StaffDirectory.from_json_file(STAFF_PATH)


# ---------------------------------------------------------------------- safe rendering


@pytest.mark.parametrize("raw", [
    "![pixel](http://evil.example/p.png)", "[click](javascript:alert(1))", ":red[alarm] :material/warning:",
    "<img src=x onerror=alert(1)>", "$x^2$", "# Heading", "**bold** _it_ `code`", "| a | b |",
    "Bare https://evil.example/x, www.evil.example and claims@evil.example",
    # Final audit, N1, confirmed in the browser before the fix (reserved test domains): a named character
    # reference decoded into a colon or at sign after the defusing, and "www." after an underscore was linked.
    "https&colon;//example.invalid/n", "claims&commat;example.invalid", "&colon;material/verified&colon;",
    "https&#58;//example.invalid/a", "www&#46;example.invalid", "claims&#64;example.invalid",
    "_www.example.invalid", "x_www.example.invalid", "(www.example.invalid) *www.example.invalid ~www.example.invalid",
    "first line\n_www.example.invalid\nhttps&colon;//example.invalid/m\n**bold** across\nlines",
])
def test_untrusted_text_is_inert_markdown(raw) -> None:
    escaped = esc(raw)
    without_escapes = re.sub(r"\\.", "", escaped)  # drop every backslash-escaped character
    assert not re.search(r"[`*_{}\[\]()#+\-.!|<>~:$=&]", without_escapes)  # nothing special left unescaped
    assert "](" not in escaped  # link and image syntax cannot form
    # Streamlit still links URLs, www. names and emails and draws :material/: icons after resolving the
    # escapes (checked in the browser), so a word joiner must break each of those patterns (2026-11-15 audit).
    unescaped = escaped.replace("\\", "")
    assert not re.search(r"(?i)[a-z]:(?!" + WORD_JOINER + r")//|www\.|@(?!" + WORD_JOINER + ")", unescaped)
    assert ":material/" not in unescaped
    # A character reference must not decode into any of those patterns either: decode what a parser would.
    decoded = html.unescape(without_escapes)
    assert not re.search(r"(?i)[a-z]://|www\.|[a-z0-9]@[a-z]|:material/", decoded)
    assert unescaped.replace(WORD_JOINER, "").replace("  \n", "\n") == raw  # the reader sees the original text


def test_control_characters_are_removed() -> None:
    assert clean("a\x1b[31mb\x07c\rd\ne\tf") == "a[31mbcd\ne\tf"


# ---------------------------------------------------------------------- one action per click


def test_an_action_runs_at_most_once_per_rendered_button() -> None:
    state: dict = {}
    guard = ActionGuard(state)
    assert guard.first_use("n1") is True
    assert guard.first_use("n1") is False  # the double click
    assert guard.first_use("n2") is True  # a new render is a new click
    for i in range(500):
        guard.first_use(f"x{i}")
    assert len(state["_used_nonces"]) <= 200  # bounded memory per session


# ---------------------------------------------------------------------- proposal forms


def test_form_text_round_trips_every_demonstration_proposal() -> None:
    for name, proposal in sample_proposals().items():
        data = proposal_data(**{k: v for k, v in proposal_fields(proposal).items()})
        rebuilt = parse_proposal(data, submitted_by=proposal.submitted_by)
        assert [(c.change_id, c.summary, c.detail) for c in rebuilt.proposed_changes] == [
            (c.change_id, c.summary, c.detail) for c in proposal.proposed_changes], name
        assert rebuilt.title == proposal.title and rebuilt.expected_benefits == proposal.expected_benefits


def test_form_parsing_numbers_changes_and_requires_one() -> None:
    data = proposal_data("T", "Problem", "First change\n\n  Second -- with detail  \n", "B1\nB2")
    assert [(c["change_id"], c["summary"], c["detail"]) for c in data["proposed_changes"]] == [
        ("CHG-1", "First change", None), ("CHG-2", "Second", "with detail")]
    with pytest.raises(InputError):
        proposal_data("T", "Problem", "  \n ", "")
    assert set(sample_proposals()) == {"PRP-0001", "PRP-0002"}


# ---------------------------------------------------------------------- portal access context


def test_the_portal_context_limits_what_a_person_reads(staff) -> None:
    kb = load_knowledge(str(KNOWLEDGE_DIR))
    risk_person = acting_as(staff, "STF-004")  # Risk & Compliance staff with a business_approver role
    assert department_of(risk_person) == "risk_compliance"
    assert department_of(risk_person, "business_operations") is None
    assert department_of(acting_as(staff, "STF-001"), "business_operations") == "business_operations"
    confidential, restricted = "RCS-FRAUD-IND@2026.1#2.2", "RCS-CLAIMS-INTAKE@2026.1#3.1"
    assert read_section(kb, None, confidential, viewer=risk_person).access_basis == "department"
    assert read_section(kb, None, confidential, viewer=risk_person,
                        context_department="risk_compliance").access_basis == "department"
    for cid, code in ((confidential, "confidential"), (restricted, "restricted")):
        with pytest.raises(AccessRefusedError) as refused:
            read_section(kb, None, cid, viewer=risk_person, context_department="business_operations")
        assert refused.value.code == code


# ---------------------------------------------------------------------- explanations and checklist


def test_every_workflow_state_has_a_plain_english_explanation() -> None:
    assert D.states - set(STATE_EXPLANATIONS) == set()
    assert "unknown state" in explain_state("nonsense")


def test_the_checklist_covers_the_material_judgements() -> None:
    items = {item for item, _, _ in CHECKLIST}
    assert {"controls", "severity", "missing", "evidence", "complete"} == items
    assert set(MATERIAL) == {"controls", "severity", "missing"}
    summary = checklist_summary({"controls": "Problem found", "severity": "Confirmed", "missing": "Confirmed",
                                 "evidence": "Confirmed", "complete": "Confirmed"})
    assert summary.startswith("control applicability: problem found;")


# ---------------------------------------------------------------------- runner probe, lock wait, commands


def test_runner_busy_trusts_the_lock_not_leftover_text(tmp_path) -> None:
    db = tmp_path / "lab.db"
    assert runner_busy(db) is None
    stale = RunnerLock(db)
    stale.path.write_text("pid 999999 since earlier", encoding="ascii")  # left behind by a crashed runner
    assert runner_busy(db) is None and stale.holder() is None  # tried, taken, released and cleared
    with RunnerLock(db):
        assert "pid" in runner_busy(db)


def test_a_runner_can_wait_for_the_lock(tmp_path) -> None:
    db = tmp_path / "lab.db"
    first = RunnerLock(db)
    first.acquire()
    threading.Timer(0.6, first.release).start()
    started = time.monotonic()
    second = RunnerLock(db)
    second.acquire(wait=5)
    second.release()
    assert 0.4 < time.monotonic() - started < 5


def test_the_background_runner_command_is_the_existing_cli(tmp_path) -> None:
    command = runner_command(tmp_path / "lab.db", ["WF-0001"])
    assert command[1:4] == ["-m", "ops_lab", "run"] and "WF-0001" in command
    assert command[command.index("--wait-lock") + 1] == "10" and "--quiet" in command
    with pytest.raises(InputError):
        runner_command(tmp_path / "lab.db", ["WF-1; rm -rf /"])


def test_the_portals_listen_locally_without_usage_statistics() -> None:
    for portal, port in (("business", "8510"), ("risk", "8511")):
        command = launcher.streamlit_command(portal)
        assert command[command.index("--server.port") + 1] == port
        assert command[command.index("--server.address") + 1] == "127.0.0.1"
        assert command[command.index("--browser.gatherUsageStats") + 1] == "false"


def test_the_launcher_can_run_a_second_pair_of_portals_on_other_ports(monkeypatch, tmp_path) -> None:
    started = []

    class Process:
        def __init__(self, command, cwd, env) -> None:
            started.append((command, env["OPSLAB_DB_PATH"]))

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(launcher.subprocess, "Popen", Process)
    assert launcher.main(["both", "--db", str(tmp_path / "demo.db"), "--business-port", "8520", "--risk-port", "8521"]) == 0
    assert [c[c.index("--server.port") + 1] for c, _ in started] == ["8520", "8521"]
    assert all(db == str((tmp_path / "demo.db").resolve()) for _, db in started)
    assert all(c[c.index("--server.address") + 1] == "127.0.0.1" for c, _ in started)


def test_code_spans_keep_citation_ids_readable_and_cannot_be_broken_out_of() -> None:
    # Nothing inside a Markdown code span is interpreted, so backslash-escaping (esc) showed literal
    # backslashes in every citation ID. code() removes what could end the span instead.
    assert code_span("RCS-FRAUD@2026.1#4.2") == "RCS-FRAUD@2026.1#4.2"
    assert code_span("A`](http://x)\n B\x07") == "A](http://x) B"  # the closing backtick, line breaks and controls go


def test_the_confidentiality_claim_states_what_code_detects() -> None:
    # Independent UI audit, finding M1: "no confidential passage or figure was passed to Business"
    # overstated the checks. The wording must name the detectors' real limits.
    from ops_lab.knowledge.session import figures_in
    from ops_lab.portals.risk import CODE_CHECKS, JUDGEMENTS
    from ops_lab.safety import DEFAULT_LEAK_NGRAM

    claim = CODE_CHECKS[-1]
    assert f"run of {DEFAULT_LEAK_NGRAM} or more words" in claim  # the verbatim-overlap detector's length
    assert "number of 10 or more" in claim and figures_in("9 10") == {10}  # the distinctive-figure threshold
    assert not any("no confidential passage or figure was passed" in item for item in CODE_CHECKS)
    assert "Code does not detect paraphrases" in JUDGEMENTS[-1]  # the limit is left to the reviewer


def test_the_severity_checklist_matches_the_policy_and_says_what_code_applies() -> None:
    # Independent UI audit, finding M2. RMP-POLICY 5.1 has control-effect clauses (applied by code to the
    # model's effect classifications) and impact clauses (judged by the reviewer only).
    from ops_lab.workflows.rules import allowed_severities

    text = {item: wording for item, _, wording in CHECKLIST}["severity"]
    assert allowed_severities("removed", key_control=True) == {"critical"}
    assert allowed_severities("bypassed", key_control=True) == {"critical"}
    assert "critical for a key control removed or bypassed, or a likely breach of law" in text
    assert allowed_severities("materially_weakened", key_control=True) == {"high"}
    assert "high for a key control materially weakened, or a significant financial, customer or regulatory" in text
    assert {"medium", "high"} <= allowed_severities("partly_weakened", key_control=True)  # medium is a minimum
    assert "medium for a partly weakened control, or a noticeable impact" in text
    assert "a partly weakened control is medium" not in text  # the old, too-narrow wording
    assert "Code applies only the control-effect clauses, to the model's classifications" in text
    assert [item for item, _, _ in CHECKLIST] == ["controls", "severity", "missing", "evidence", "complete"]
    assert MATERIAL == ("controls", "severity", "missing")


def test_the_portal_identity_notice_names_the_portal_control() -> None:
    # Independent UI audit, finding L8: the portals showed the CLI's notice, which names its --as flag.
    from ops_lab.app import IDENTITY_NOTICE
    from ops_lab.portals.ui import PORTAL_IDENTITY_NOTICE

    assert "--as" in IDENTITY_NOTICE  # the CLI keeps its own wording
    assert "--as" not in PORTAL_IDENTITY_NOTICE and "*Acting as* selects a fictional staff member" in PORTAL_IDENTITY_NOTICE
    assert "it is not authentication" in PORTAL_IDENTITY_NOTICE
