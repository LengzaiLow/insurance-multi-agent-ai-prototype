"""Read-only viewer for claim review reports produced through Hermes3D.

    http://localhost:8502/?report=RVW-XXXXXXXXXX

Opens the exact report the adapter saved when the review finished. It never runs a
review and never calls the LLM. Before showing a report it checks the snapshot's
SHA-256 against the ``report_sha256`` that v1's ReviewService wrote to the audit log
when the report was generated, so what you see is the report that was produced.

Run from the same virtual environment as the adapter (see start-viewer.ps1):

    streamlit run report_viewer.py --server.port 8502 --server.address 127.0.0.1
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import streamlit as st

from claims_assistant.audit import AuditLog
from claims_assistant.config import Settings
from claims_assistant.reporting.render import escape_markdown, render_markdown
from claims_assistant.reporting.schema import ClaimReviewReport

SNAPSHOT_DIR = Path(
    os.environ.get("CLAIMS_REPORT_SNAPSHOT_DIR") or Path(__file__).resolve().parent / "report_snapshots"
)
REPORT_ID_RE = re.compile(r"^RVW-[0-9A-F]{10}$")

st.set_page_config(page_title="Claims Report Viewer", page_icon=":material/description:", layout="wide")

# Presentation (2026-11-15): the FMI platform's visual system. The only HTML is this static stylesheet, built
# from constants; report text is shown by Streamlit's Markdown renderer, never as HTML, and every report value
# in it is escaped by render_markdown (claim and model text are untrusted).
STYLESHEET = """<style>
[data-testid="stMainBlockContainer"]{max-width:1180px;padding-top:1.75rem;padding-bottom:4rem;}
[class*="st-key-hero"]{background:#FFFFFF;border:1px solid #D3DCE8;border-top:4px solid #0369A1;
  border-radius:12px;padding:.9rem 1.25rem .8rem 1.25rem;box-shadow:0 1px 2px rgba(16,24,40,.05);}
[class*="st-key-hero"] h2{padding:0;margin:0;}
[class*="st-key-card"]{background:#FFFFFF !important;box-shadow:0 1px 2px rgba(16,24,40,.05);}
[class*="st-key-card-report"] h1{font-size:1.6rem;}
[class*="st-key-card-report"] h2{font-size:1.15rem;margin-top:.75rem;}
[class*="st-key-card-report"] em{font-style:normal;color:#475467;}
[class*="st-key-card-report"] h2 em{font-weight:400;}
[class*="st-key-card-report"] thead tr:has(> th:first-child:empty){display:none;}
@media (max-width: 900px){[data-testid="stMainBlockContainer"]{padding-top:4rem;}}
</style>"""


def audit_hashes() -> dict[str, dict]:
    settings = Settings.from_env()
    return {
        record["report_id"]: record
        for record in AuditLog(settings.audit_dir).records()
        if record.get("type") == "review" and "report_id" in record
    }


def show_index(audit: dict[str, dict]) -> None:
    with st.container(border=True, key="card-index"):
        st.subheader("Saved reports")
        st.caption("Each report is shown only after its SHA-256 matches the audit log entry written when it was "
                   "generated.")
        snapshots = sorted(SNAPSHOT_DIR.glob("RVW-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not snapshots:
            st.info("No reports have been saved yet. Ask the Claims Review Agent in Hermes3D to review a claim.")
            return
        for path in snapshots[:50]:
            report_id = path.stem
            if not REPORT_ID_RE.fullmatch(report_id):
                continue
            record = audit.get(report_id, {})
            # The ID passed REPORT_ID_RE; audit-log values are data, so they are escaped like report text.
            st.markdown(
                f"- [{report_id}](?report={report_id}) - {escape_markdown(record.get('claim_id', '?'))}, "
                f"{escape_markdown(record.get('recorded_at', 'not in audit log'))}"
            )


def show_report(report_id: str, audit: dict[str, dict]) -> None:
    path = SNAPSHOT_DIR / f"{report_id}.json"
    if not path.is_file():
        st.error(f"No saved report {report_id}.")
        return
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    record = audit.get(report_id)
    if record is None:
        st.error("This report is not in the audit log, so its integrity cannot be verified. It is not shown.")
        return
    if record.get("report_sha256") != digest:
        st.error("The saved report does not match the audit log hash. It is not shown.")
        return
    report = ClaimReviewReport.model_validate_json(data)

    st.success(
        f"Exact report {report_id} as generated on {record.get('recorded_at')}. "
        f"Integrity verified against the audit log (SHA-256 {digest[:12]}...). Read-only; no review was rerun.",
        icon=":material/verified:",
    )
    with st.container(border=True, key="card-report"):
        st.markdown(render_markdown(report))
    st.download_button("Download report (JSON)", data, file_name=f"{report_id}.json", mime="application/json")


def main() -> None:
    st.html(STYLESHEET)
    with st.container(key="hero-viewer"):
        left, right = st.columns([3, 2], vertical_alignment="center")
        with left:
            st.caption("FMI · AI Operations Platform")
            st.markdown("## Claims Review Report Viewer")
            st.caption(
                "Read-only - fictional claims - decision support only. Every report's status is "
                "Human Review Required; decisions on the claim are made by a human claims officer."
            )
        with right:
            st.markdown(":gray-badge[:material/visibility: Read-only] "
                        ":green-badge[:material/verified: Checked against the audit log] "
                        ":orange-badge[:material/person: Human Review Required]")
    audit = audit_hashes()
    requested = st.query_params.get("report", "")
    if not requested:
        show_index(audit)
        return
    report_id = requested.strip().upper()
    if not REPORT_ID_RE.fullmatch(report_id):
        st.error("Invalid report ID. Expected the form RVW- followed by 10 hexadecimal characters.")
        return
    show_report(report_id, audit)
    st.markdown("[All saved reports](?)")


main()
