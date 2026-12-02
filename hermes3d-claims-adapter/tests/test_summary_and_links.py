from __future__ import annotations

import hashlib

import pytest

from claims_assistant.reporting.schema import ClaimReviewReport

import adapter

CLAIMS_APP = adapter.DEPARTMENT_APPS["claims"]


def test_summary_is_compact_and_built_from_report_fields(report):
    summary = adapter.build_summary(report, CLAIMS_APP)

    assert len(summary.split()) <= 150
    assert f"**{report.claim_id} - preliminary review complete**" in summary
    assert "**Status:** Human Review Required" in summary
    assert (
        f"{len(report.missing_information)} missing, {len(report.invalid_information)} invalid" in summary
    )
    for issue in [*report.missing_information, *report.invalid_information][:3]:
        assert issue.label in summary
    for extract in report.policy_extracts[:4]:
        assert extract.citation_id.replace("#", "\\#") in summary
    assert "No coverage, liability, excess or payment decision has been made." in summary
    assert f"{len(report.generation.tool_calls)} tool calls" in summary
    assert f"[Open Full Report](http://localhost:8502/?report={report.report_id})" in summary


def test_summary_excludes_model_written_prose(report):
    # The narrative summary may be model-written in LLM mode; the chat summary never repeats it.
    summary = adapter.build_summary(report, CLAIMS_APP)
    assert report.summary not in summary


def test_markdown_in_report_text_is_escaped():
    assert adapter._md("[x](javascript:alert(1)) <b>") == "\\[x\\](javascript:alert(1)) \\<b\\>"


def test_snapshot_bytes_match_audit_hash_and_round_trip(report, tmp_dirs):
    snapshots, _ = tmp_dirs
    path = adapter.save_snapshot(report)

    assert path.parent == snapshots and path.name == f"{report.report_id}.json"
    data = path.read_bytes()
    audit_hash = hashlib.sha256(report.model_dump_json().encode("utf-8")).hexdigest()
    assert hashlib.sha256(data).hexdigest() == audit_hash
    assert ClaimReviewReport.model_validate_json(data) == report


@pytest.mark.parametrize("bad", ["../etc/passwd", "RVW-1234", "rvw-0123456789", "RVW-0123456789x", ""])
def test_links_require_a_valid_report_id(bad):
    with pytest.raises(ValueError):
        CLAIMS_APP.link(bad)


@pytest.mark.parametrize(
    "url", ["https://example.com", "http://192.168.1.10:8502", "javascript:alert(1)", "file:///C:/x"]
)
def test_department_app_urls_must_be_localhost(url):
    with pytest.raises(ValueError):
        adapter._local_url(url)


def test_claim_id_extraction_uses_last_user_message():
    messages = [
        {"role": "user", "content": "Review CLM-1001"},
        {"role": "assistant", "content": "..."},
        {"role": "user", "content": [{"type": "text", "text": "now review clm-1004 please"}]},
    ]
    text = adapter._last_user_message(messages)
    assert adapter.CLAIM_ID_RE.search(text).group(0).upper() == "CLM-1004"
