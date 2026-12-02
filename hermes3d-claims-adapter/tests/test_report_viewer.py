"""Read-only report viewer, run headless with Streamlit's AppTest."""

from __future__ import annotations

import html
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from claims_assistant.reporting.render import WORD_JOINER, render_markdown
from claims_assistant.reporting.schema import ClaimantStatement, Observation, ReportItem, SafetyFlag

import adapter

VIEWER = str(Path(__file__).resolve().parents[1] / "report_viewer.py")


def _open(report_id: str | None) -> AppTest:
    app = AppTest.from_file(VIEWER, default_timeout=60)
    if report_id is not None:
        app.query_params["report"] = report_id
    return app.run()


def test_opens_the_exact_saved_report(report, service):
    adapter.save_snapshot(report)
    reviews_before = len(service.audit_log.records())

    app = _open(report.report_id)

    assert not app.exception
    assert "Integrity verified" in app.success[0].value
    shown = [block.value for block in app.markdown]
    assert render_markdown(report).rstrip("\n") in shown  # Streamlit strips the trailing newline
    assert len(service.audit_log.records()) == reviews_before  # viewing never reruns a review


def test_refuses_a_snapshot_that_does_not_match_the_audit_hash(report, tmp_dirs):
    snapshots, _ = tmp_dirs
    path = adapter.save_snapshot(report)
    path.write_bytes(path.read_bytes().replace(b"Human Review Required", b"Human Review Requirex", 1))

    app = _open(report.report_id)

    assert "does not match the audit log hash" in app.error[0].value
    assert not app.success


def test_refuses_a_report_missing_from_the_audit_log(service, tmp_dirs):
    unaudited = service.review("CLM-1002", mode="deterministic", audit=False)
    adapter.save_snapshot(unaudited)

    app = _open(unaudited.report_id)

    assert "not in the audit log" in app.error[0].value


@pytest.mark.parametrize("bad", ["../../etc/passwd", "RVW-NOPE", "<script>"])
def test_rejects_invalid_report_ids(bad, tmp_dirs):
    app = _open(bad)
    assert "Invalid report ID" in app.error[0].value


def test_index_lists_saved_reports(report):
    adapter.save_snapshot(report)
    app = _open(None)
    assert any(report.report_id in block.value for block in app.markdown)


# ---------------------------------------------------------------------- untrusted text (audit finding H1)

PAYLOADS = (
    "![pixel](http://evil.example/p.png)",
    "[Open the payment portal](https://evil.example/login)",
    "<img src=x onerror=alert(1)> <a href='https://evil.example'>link</a>",
    ":green-badge[APPROVED] :material/check_circle: :red[Pay now]",
    "**Claim approved** _pay_ ~~declined~~",
    "line one\n\n# Claim approved\n- Pay the claim",
    "Bare https://evil.example/x and www.evil.example, mail claims@evil.example",
    # Final verification, N1 (confirmed in the browser before the claims assistant's fix b6c1793):
    "https&colon;//example.invalid/n and claims&commat;example.invalid &colon;material/verified&colon;",
    "_www.example.invalid x_www.example.invalid (www.example.invalid) *www.example.invalid",
)


def _hostile(report, payload: str):
    """The report as if the claim and the model had written ``payload`` into every field they fill."""
    return report.model_copy(update={
        "claim_id": payload, "summary": payload, "summary_source": "model_suggestion",
        "claimant_statements": [ClaimantStatement(field_path="incident.description", label="Description",
                                                  text=payload, note=payload)],
        "observations": [Observation(statement=payload, citations=[payload])],
        "uncertainties": [ReportItem(text=payload, source="model_suggestion")],
        "recommended_next_steps": [ReportItem(text=payload, source="model_suggestion")],
        "safety_flags": [SafetyFlag(kind=payload, detail=payload, location=payload)],
    })


def _active(markdown: str) -> str:
    """What a Markdown parser would interpret: code spans and backslash-escaped characters removed."""
    return re.sub(r"\\.", "", re.sub(r"`[^`\n]*`", "", markdown))


@pytest.mark.parametrize("payload", PAYLOADS)
def test_a_report_with_hostile_text_is_shown_inert(service, tmp_dirs, payload):
    bad = _hostile(service.review("CLM-1004", mode="deterministic"), payload)
    service.audit_log.record_review(bad)  # the audit hash matches, so the viewer shows it as verified
    adapter.save_snapshot(bad)

    app = _open(bad.report_id)

    assert not app.exception and "Integrity verified" in app.success[0].value
    [body] = [block.value for block in app.markdown if block.value.startswith("# Preliminary claim review")]
    active = _active(body)
    for construct in ("](", "![", "<", ":green-badge[", ":material/", ":red[", "://", "www.", "~~"):
        assert construct not in active, construct  # no link, image, HTML, directive or autolink
    assert not [line for line in body.splitlines() if line.startswith("# ")][1:]  # one title only
    # Streamlit links a URL, www. name or email and draws a :material/: icon even after resolving backslash
    # escapes (checked in the browser), so those patterns must also be broken by a word joiner.
    unescaped = re.sub(r"`[^`\n]*`", "", body).replace("\\", "")
    assert not re.search(r"(?i)[a-z]:(?!" + WORD_JOINER + r")//|www\.|@(?!" + WORD_JOINER + ")", unescaped)
    assert ":material/" not in unescaped
    decoded = html.unescape(active)  # a character reference must not decode into any of those patterns either
    assert not re.search(r"(?i)[a-z]://|www\.|[a-z0-9]@[a-z]|:material/", decoded)
    index = _open(None)  # the index shows the audit log's claim ID, escaped as well
    listed = "\n".join(block.value for block in index.markdown if bad.report_id in block.value)
    assert bad.report_id in listed and "](" not in _active(listed.split(") - ", 1)[1])
