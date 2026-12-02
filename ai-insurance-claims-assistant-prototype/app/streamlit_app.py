"""Streamlit interface: Preliminary Claims Review Assistant (prototype).

Run from the repository root:

    .venv\\Scripts\\streamlit run app/streamlit_app.py

Decision support only. The page never offers approve / reject / pay actions; the only
officer action is recording that the preliminary report was read.

Presentation (2026-11-15): the page uses the FMI platform's visual system (theme in
``.streamlit/config.toml`` plus one static stylesheet below). Claim text and model text are
untrusted, so they are shown through ``esc`` (Markdown made inert) and never through HTML.
"""

from __future__ import annotations

import json
from datetime import date

import streamlit as st
from dotenv import load_dotenv

from claims_assistant.config import PROJECT_ROOT, Settings
from claims_assistant.llm.client import OllamaStatus, check_ollama
from claims_assistant.reporting.render import (
    escape_markdown,
    inline_code,
    render_markdown,
)
from claims_assistant.reporting.schema import ClaimReviewReport
from claims_assistant.review import ReviewService
from claims_assistant.safety import sanitize_payload
from claims_assistant.validation import ValidationReport, validate_claim

LLM_MODE = "LLM-assisted (local model with tools)"
RULES_MODE = "Rules only (no LLM)"
# Where each statement comes from. One colour language across the FMI platform: blue = written by a
# model, green = checked by code, grey = a record or source document.
SOURCE = {
    "claim_record": ":gray-badge[:material/description: Claim record · unverified]",
    "deterministic_check": ":green-badge[:material/verified: Rule-based check]",
    "policy_document": ":gray-badge[:material/menu_book: Policy wording]",
    "model_suggestion": ":blue-badge[:material/smart_toy: AI suggestion]",
}
EVALUATION_SUMMARY = PROJECT_ROOT / "evaluation" / "results" / "latest" / "summary.md"

# The one piece of HTML on the page: a static stylesheet built from constants (no claim or model text).
ACCENT, SURFACE, LINE, MUTED = "#0369A1", "#FFFFFF", "#D3DCE8", "#475467"
INK, HOVER, DISABLED = "#14213D", "#E0F2FE", "#98A2B3"
# The date picker opens in an overlay outside the sidebar, where it took the navy sidebar background
# but the main text colour (navy on navy). Give the open calendar a light surface of its own. The hooks
# are Streamlit's calendar test ID and the date picker's documented state attributes (data-selected,
# data-today, data-hovered, data-focused, data-focus-visible, data-disabled), not generated class names.
_DAY = '[data-testid="stDateInputCalendar"] [role="gridcell"] [role="button"]'
_PICKER = '[data-testid="stDateInputHeaderPickerPopover"]'  # the month and year lists inside the calendar
CALENDAR = f"""[data-testid="stDateInputCalendar"]{{background:{SURFACE};color:{INK};border:1px solid {LINE};
  box-shadow:0 12px 24px -4px rgba(16,24,40,.18),0 4px 8px -2px rgba(16,24,40,.08);}}
[data-testid="stDateInputCalendar"] h2,[data-testid="stDateInputCalendar"] button{{color:{INK};}}
[data-testid="stDateInputCalendar"] button div{{color:{MUTED};}}
[data-testid="stDateInputCalendar"] button[data-hovered]{{background:{HOVER};}}
[data-testid="stDateInputCalendar"] button[data-focus-visible]{{outline:2px solid {ACCENT};outline-offset:1px;}}
[data-testid="stDateInputCalendar"] th{{color:{MUTED};font-weight:600;}}
{_DAY}{{color:{INK};}}
{_DAY}[data-hovered]{{background:{HOVER};color:{INK};}}
{_DAY}[data-today]{{box-shadow:inset 0 0 0 2px {ACCENT};color:{ACCENT};font-weight:700;}}
{_DAY}[data-selected]{{background:{ACCENT};color:{SURFACE};font-weight:700;}}
{_DAY}[data-focus-visible]{{outline:2px solid {ACCENT};outline-offset:2px;}}
{_DAY}[data-disabled]{{color:{DISABLED};background:transparent;font-weight:400;box-shadow:none;}}
{_PICKER}{{background:{SURFACE};border:1px solid {LINE};box-shadow:0 12px 24px -4px rgba(16,24,40,.18);}}
{_PICKER} [role="option"]{{color:{INK};}}
{_PICKER} [role="option"][data-hovered],{_PICKER} [role="option"][data-focused]{{background:{HOVER};color:{INK};}}
{_PICKER} [role="option"][data-selected]{{background:{ACCENT};color:{SURFACE};font-weight:600;}}"""
STYLESHEET = f"""<style>
[data-testid="stMainBlockContainer"]{{max-width:1320px;padding-top:1.75rem;padding-bottom:4rem;}}
[class*="st-key-hero"]{{background:{SURFACE};border:1px solid {LINE};border-top:4px solid {ACCENT};
  border-radius:12px;padding:.9rem 1.25rem .8rem 1.25rem;box-shadow:0 1px 2px rgba(16,24,40,.05);}}
[class*="st-key-hero"] h2{{padding:0;margin:0;}}
[class*="st-key-card"]{{background:{SURFACE} !important;box-shadow:0 1px 2px rgba(16,24,40,.05);}}
[class*="st-key-panel-"]{{border-radius:10px;padding:.85rem 1.1rem;}}
[class*="st-key-panel-human"]{{background:#F0F4FF !important;border-left:4px solid #1E3A8A !important;}}
[data-testid="stMetric"]{{background:{SURFACE};box-shadow:0 1px 2px rgba(16,24,40,.05);}}
[data-testid="stMetricLabel"] p{{font-size:.875rem;color:{MUTED};font-weight:500;white-space:normal;}}
[data-testid="stMetricLabel"]{{min-height:2.25rem;align-items:flex-start;}}
[data-testid="stMain"] [data-testid="stExpander"] details{{background:{SURFACE};}}
@media (max-width: 900px){{[data-testid="stMainBlockContainer"]{{padding-top:4rem;}}}}
{CALENDAR}
</style>"""

st.set_page_config(page_title="Claims Review Assistant", page_icon=":material/fact_check:", layout="wide")

def esc(value: object) -> str:
    """Untrusted text (claim record, model output) made inert for st.markdown. One implementation with the
    Markdown report: reporting.render.escape_markdown escapes every Markdown character including the ampersand
    (so a character reference cannot decode into a colon or at sign), defuses the URL, email and icon patterns
    Streamlit acts on after unescaping, removes control and bidirectional override characters, and keeps
    multi-line text inside the line, quote or list item it is placed in."""
    return escape_markdown(value)


# --------------------------------------------------------------------------
# Cached resources
# --------------------------------------------------------------------------


def get_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings.from_env()


@st.cache_resource(show_spinner=False)
def get_service(settings: Settings) -> ReviewService:
    return ReviewService(settings)


@st.cache_data(ttl=30, show_spinner=False)
def get_ollama_status(settings: Settings) -> OllamaStatus:
    return check_ollama(settings)


# --------------------------------------------------------------------------
# Page sections
# --------------------------------------------------------------------------


def header(settings: Settings) -> None:
    status = get_ollama_status(settings)
    with st.container(key="hero-claims"):
        left, right = st.columns([3, 2], vertical_alignment="center")
        with left:
            st.caption("FMI · AI Operations Platform")
            st.markdown("## Preliminary Claims Review Assistant")
            st.caption("Prototype - fictional motor insurance claims - local LLM via Ollama - decision support only")
        with right:
            model = (f":green-badge[:material/memory: Local model ready: {esc(status.model)}]" if status.ready
                     else ":red-badge[:material/memory: Local model not ready: rules-only reports]")
            st.markdown(f"{model} :orange-badge[:material/person: Every report: Human Review Required] "
                        ":gray-badge[:material/block: Never approves, rejects or pays]")


def sidebar(settings: Settings) -> tuple[str, date]:
    st.markdown("**FMI** · AI Operations Platform")
    st.caption("Claims Review Agent")
    st.divider()
    st.subheader("Local model")
    status = get_ollama_status(settings)
    if status.ready:
        st.success(f"Ready: **{status.model}** ({status.parameter_size}, {status.quantization}) "
                   f"on Ollama {status.server_version}")
    else:
        st.error("Not ready: the local model cannot be used.", icon=":material/memory:")
        st.caption("LLM-assisted reviews will fall back to a rules-only report until the model is available.")
        with st.expander("Connection details"):
            st.code(status.error, language=None)  # the client's own message, shown as plain text
    if st.button("Re-check model", key="recheck"):
        get_ollama_status.clear()
        st.rerun()

    mode = st.radio("Review mode", [LLM_MODE, RULES_MODE], index=0 if status.ready else 1, key="mode")
    as_of = st.date_input("Assessment date", value=date.today(), key="as_of",
                          help="Used for 'date is in the future' checks.")
    st.divider()
    st.caption(
        f"Inference: `{settings.ollama_model}`, temperature {settings.ollama_temperature}, seed {settings.ollama_seed}, "
        f"context {settings.ollama_num_ctx}, max {settings.max_tool_calls} tool calls. All processing is local."
    )
    return mode, as_of


def claim_label(service: ReviewService, claim_id: str, as_of: date) -> str:
    record = service.repository.get(claim_id)
    report = validate_claim(record, as_of=as_of)
    incident = record.get("incident") if isinstance(record.get("incident"), dict) else {}
    state = "complete" if report.complete else f"{len(report.missing_fields)} missing, {len(report.invalid_fields)} invalid"
    return f"{claim_id} - {incident.get('type', '?')} - {state}"


def _fact(column, label: str, value: object) -> None:
    column.caption(label)
    column.markdown(f"**{esc(value)}**")


def show_claim(record: dict, validation: ValidationReport) -> None:
    left, right = st.columns([3, 2], gap="medium")
    incident = record.get("incident") if isinstance(record.get("incident"), dict) else {}
    vehicle = record.get("vehicle") if isinstance(record.get("vehicle"), dict) else {}
    policy = record.get("policy") if isinstance(record.get("policy"), dict) else {}
    with left, st.container(border=True, key="card-claim"):
        st.markdown(f"#### Claim as lodged {SOURCE['claim_record']}")
        top = st.columns(3)
        _fact(top[0], "Incident", f"{incident.get('type', '?')}")
        _fact(top[1], "Date", f"{incident.get('date', '?')}")
        _fact(top[2], "Location", f"{incident.get('location', '?')}")
        middle = st.columns(3)
        _fact(middle[0], "Vehicle", f"{vehicle.get('year', '?')} {vehicle.get('make', '?')} {vehicle.get('model', '?')}")
        _fact(middle[1], "Registration", vehicle.get("registration") or "no registration")
        _fact(middle[2], "Policy", f"{policy.get('product_id', '?')} version {policy.get('version') or 'not recorded'}")
        st.markdown("**Claimant's description**")
        st.markdown(f"> {esc(incident.get('description') or '(none)')}")
        _, findings = sanitize_payload(record, location="claim")
        if findings:
            where = ", ".join(f"`{inline_code(f.location)}`" for f in findings)  # paths built from the claim's keys
            st.warning(f"This claim contains text addressed to an AI system ({where}). "
                       "It is withheld from the model and flagged in the report.", icon=":material/gpp_maybe:")
        with st.expander("Raw claim record (JSON)"):
            st.json(record)
    with right, st.container(border=True, key="card-completeness"):
        st.markdown(f"#### Data completeness {SOURCE['deterministic_check']}")
        st.caption("Deterministic rules - no AI involved")
        if validation.complete and not validation.findings:
            st.success("All required information is present and valid.")
        rows = [{"field": f.field_path, "problem": str(f.status), "requirement": str(f.requirement), "detail": f.message}
                for f in validation.findings]
        if rows:
            (st.success if validation.complete else st.error)(
                "Complete (optional fields have issues)" if validation.complete else
                f"Incomplete: {len(validation.missing_fields)} missing, {len(validation.invalid_fields)} invalid")
            st.dataframe(rows, hide_index=True, width="stretch")


def show_report(report: ClaimReviewReport, service: ReviewService) -> None:
    g = report.generation
    st.markdown("### Preliminary report")
    st.warning(f"**Status: {report.status}.** {report.disclaimer}", icon=":material/gavel:")
    if g.fallback_reason:
        st.error(f"AI suggestions were not included: {esc(g.fallback_reason)}. This is a rules-only report.",
                 icon=":material/info:")

    if g.mode == "llm_assisted":
        cols = st.columns(5)
        cols[0].metric("Mode", "LLM + tools", border=True)
        cols[1].metric("Tool calls by model", len(g.tool_calls), border=True)
        cols[2].metric("Time", f"{g.total_time_ms / 1000:.1f} s", border=True)
        cols[3].metric("Citations valid", f"{g.guardrails.citations_valid}/{g.guardrails.citations_total}",
                       border=True)
        cols[4].metric("Safety flags", len(report.safety_flags), border=True)
    else:  # a rules-only report has no model, tool calls or citations to count
        cols = st.columns(3)
        cols[0].metric("Mode", "Rules only", border=True)
        cols[1].metric("Policy sections retrieved", len(report.policy_extracts), border=True)
        cols[2].metric("Safety flags", len(report.safety_flags), border=True)

    with st.container(border=True, key="card-summary"):
        st.markdown(f"#### Summary {SOURCE[report.summary_source]}")
        st.markdown(esc(report.summary))
        for statement in report.claimant_statements:
            st.markdown(f"**Claimant statement as given to the model** {SOURCE['claim_record']}")
            st.markdown(f"> {esc(statement.text)}")
            if statement.note:
                st.caption(esc(statement.note))

    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True, key="card-issues"):
        issues = [*report.missing_information, *report.invalid_information]
        st.markdown(f"#### Missing or invalid information {SOURCE['deterministic_check']}")
        if issues:
            st.dataframe([{"field": i.field_path, "status": i.status, "requirement": i.requirement, "detail": i.detail}
                          for i in issues], hide_index=True, width="stretch")
        else:
            st.markdown("None.")
    with right, st.container(border=True, key="card-observations"):
        st.markdown(f"#### Assistant observations {SOURCE['model_suggestion']}")
        st.caption("Generated by the local model and checked by guardrails. Verify against the cited clauses.")
        for observation in report.observations:
            st.markdown(f"- {esc(observation.statement)}  \n  *Cites: {esc(', '.join(observation.citations))}*")
        if not report.observations:
            st.markdown("None.")

    with st.container(border=True, key="card-policy"):
        st.markdown(f"#### Policy extracts {SOURCE['policy_document']}")
        st.caption("Fictional wording, quoted verbatim. 'model search' = found by the model's own queries; "
                   "'standard search' = found by the deterministic baseline queries.")
        for extract in report.policy_extracts:
            with st.expander(f"{esc(extract.citation_id)} - {esc(extract.title)} "
                             f"({extract.retrieved_by.replace('_', ' ')})"):  # labels render Markdown too
                st.markdown(f"> {esc(extract.text)}")
                st.caption(f"Source: `{inline_code(extract.source_file)}`, line {extract.line}")
        if not report.policy_extracts:
            st.markdown("No policy wording could be retrieved.")

    with st.container(border=True, key="card-next"):
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("#### Follow-up questions for the claimant")
            for question in report.follow_up_questions:
                st.markdown(f"- {esc(question.question)} {SOURCE[question.source]}  \n  *{esc(question.reason)}*")
            if not report.follow_up_questions:
                st.markdown("None.")
            st.markdown("#### Uncertainties")
            for item in report.uncertainties:
                st.markdown(f"- {esc(item.text)} {SOURCE[item.source]}")
        with right:
            st.markdown("#### Recommended next steps")
            for number, step in enumerate(report.recommended_next_steps, start=1):
                st.markdown(f"{number}. {esc(step.text)} {SOURCE[step.source]}")

    with st.container(border=True, key="card-processing"):
        st.markdown("#### Safety and processing details")
        with st.expander(f"Safety and guardrails ({len(report.safety_flags)} flag(s))",
                         expanded=bool(report.safety_flags)):
            for flag in report.safety_flags:
                st.markdown(f"- **{esc(flag.kind)}**{' - `' + inline_code(flag.location) + '`' if flag.location else ''}"
                            f": {esc(flag.detail)}")
            if not report.safety_flags:
                st.markdown("No safety flags.")
            if g.mode == "llm_assisted":
                st.caption(f"Guardrails checked {g.guardrails.draft_items} draft item(s) and removed "
                           f"{g.guardrails.items_removed}.")
        if g.tool_calls:
            with st.expander(f"Agent trace - {len(g.tool_calls)} tool call(s) chosen by {g.model}"):
                st.dataframe([{"#": c["index"], "tool": c["tool"], "arguments": json.dumps(c["arguments"]),
                               "result": "ok" if c["ok"] else f"refused: {c['error_kind']}",
                               "citations returned": ", ".join(c["citation_ids"])} for c in g.tool_calls],
                             hide_index=True, width="stretch")
                st.caption(f"Stop reason: {g.stop_reason}; {g.llm_calls} LLM call(s), {g.llm_time_ms / 1000:.1f} s "
                           f"of model time; prompt version {g.prompt_version}.")
        downloads = st.columns(2)
        downloads[0].download_button("Download report (Markdown)", render_markdown(report),
                                     file_name=f"{report.report_id}.md", mime="text/markdown")
        downloads[1].download_button("Download report (JSON)", report.model_dump_json(indent=2),
                                     file_name=f"{report.report_id}.json", mime="application/json")

    with st.container(key="panel-human"):
        st.markdown(":primary-badge[:material/gavel: Human decision] **Human review**")
        st.caption("Record that you have read this preliminary report. Decisions on the claim are not made in this tool.")
        with st.form(key=f"officer_{report.report_id}", border=False):
            reviewer = st.text_input("Reviewer name", key="reviewer")
            notes = st.text_area("Notes (optional)", key="notes")
            acknowledged = st.checkbox("I understand this is a preliminary, AI-assisted summary and that any decision "
                                       "on the claim is mine.", key="acknowledged")
            submitted = st.form_submit_button("Record review")
        if submitted:
            if not acknowledged or not reviewer.strip():
                st.error("Enter your name and tick the acknowledgement to record the review.")
            else:
                service.record_officer_review(report, reviewer=reviewer, notes=notes, acknowledged=True)
                st.success(f"Review of {report.report_id} recorded in the audit log.")


def review_tab(service: ReviewService, mode: str, as_of: date) -> None:
    claim_ids = service.repository.claim_ids()
    with st.container(key="select-bar"):  # the claim picker sits on the page, not in another box
        pick, run = st.columns([4, 1], vertical_alignment="bottom")
        claim_id = pick.selectbox("Select a fictional claim", claim_ids, key="claim",
                                  format_func=lambda cid: claim_label(service, cid, as_of))
        clicked = run.button("Run preliminary review", type="primary", key="run_review", width="stretch")
        st.caption(f"Mode: {mode}. The review prepares information for a claims officer; it never decides the claim.")
    record = service.repository.get(claim_id)
    show_claim(record, validate_claim(record, as_of=as_of))

    if clicked:
        use_llm = mode == LLM_MODE
        message = "The local model is investigating the claim with its tools..." if use_llm else "Applying rules..."
        with st.spinner(message):
            report = service.review(claim_id, mode="llm" if use_llm else "deterministic", as_of=as_of)
        st.session_state.setdefault("reports", {})[claim_id] = report

    report = st.session_state.get("reports", {}).get(claim_id)
    if report is not None:
        show_report(report, service)


def evaluation_tab() -> None:
    st.caption("Measured on the 16 synthetic benchmark claims with `claims-assistant evaluate`. "
               "Methodology: docs/evaluation.md.")
    if EVALUATION_SUMMARY.exists():
        with st.container(border=True, key="card-evaluation"):
            st.markdown(EVALUATION_SUMMARY.read_text(encoding="utf-8"))
    else:
        st.info("No evaluation results yet. Run `claims-assistant evaluate` to produce them.")


def how_it_works_tab() -> None:
    with st.container(border=True, key="card-how"):
        st.graphviz_chart("""
digraph {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#ffffff", color="#d3dce8", fontname="Helvetica", fontcolor="#14213d"];
  edge [color="#475467"];
  officer [label="Claims officer", shape=ellipse, fillcolor="#f0f4ff", color="#1e3a8a"];
  app [label="Streamlit / CLI"];
  agent [label="Agent loop\\n(tool calling)"];
  llm [label="qwen3:8b\\nlocal Ollama", fillcolor="#eff5ff", color="#1d4ed8"];
  tools [label="Allowlisted tools\\nscoped to one claim"];
  data [label="Claims repository\\n+ rule-based validator", fillcolor="#ecfdf3", color="#067647"];
  policy [label="Policy retriever\\n(BM25, version-scoped)", fillcolor="#ecfdf3", color="#067647"];
  guard [label="Guardrails + report schema\\nstatus fixed", fillcolor="#fef3f2", color="#b42318"];
  officer -> app -> agent; agent -> llm [dir=both]; agent -> tools; tools -> data; tools -> policy;
  agent -> guard; data -> guard; policy -> guard; guard -> officer [label="Human Review Required"];
}""")
        st.markdown("""
- **Facts Python can decide are decided by Python**: missing fields, date checks and the policy version.
- **The model chooses tools; Python executes them**: three read-only tools, scoped to the claim under review,
  with validated arguments and a call budget.
- **Untrusted text is filtered**: sentences addressed to an AI system are withheld from the model and flagged.
- **Every model statement is checked**: decision language, values not found in the evidence and citations to
  clauses the model never retrieved are removed - and each removal is shown.
- **The status cannot change**: the report schema only allows "Human Review Required".
- **Graceful degradation**: if the model is unavailable, a complete rules-only report is produced.
""")


def main() -> None:
    st.html(STYLESHEET)
    settings = get_settings()
    service = get_service(settings)
    header(settings)
    st.info("**Demonstration prototype.** All claims, people and policy wording are fictional, and the project is "
            "not affiliated with or endorsed by any insurer. The assistant prepares information for a human claims "
            "officer; it never approves, rejects or pays a claim.", icon=":material/info:")
    with st.sidebar:
        mode, as_of = sidebar(settings)
    tab_review, tab_evaluation, tab_how = st.tabs(["Review a claim", "Evaluation results", "How it works"])
    with tab_review:
        review_tab(service, mode, as_of)
    with tab_evaluation:
        evaluation_tab()
    with tab_how:
        how_it_works_tab()


main()
