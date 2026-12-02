"""Render a ClaimReviewReport as plain text (CLI) or Markdown (download / demo).

In the Markdown report every value taken from the report (claim record text, model output, policy
wording, field paths, tool arguments) is escaped, because claim and model text are untrusted: it
must not be able to open a link or image, emit HTML, add a heading, list or table row, or style
itself with a Streamlit directive such as ``:green-badge[...]``. Only the report's own headings,
labels and layout are Markdown.
"""

from __future__ import annotations

import json
import re
import textwrap

from claims_assistant.reporting.schema import ClaimReviewReport

# Control characters, and the bidirectional embedding, override and isolate controls that can make text
# display in a different order from how it reads (U+202A-U+202E, U+2066-U+2069).
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~:$=&])")
WORD_JOINER = "⁠"  # invisible and unbreakable; splits a pattern without changing what a reader sees
# Every "www.", whatever precedes it: Streamlit links "_www.example" too, and \b does not separate "_" from "w".
_WWW = re.compile(r"(?i)(www)\.")


def defuse_autolinks(text: str) -> str:
    """Break the patterns Streamlit's renderer turns into links or icons after it has resolved backslash
    escapes (checked in the browser with Streamlit 1.67): URL schemes and ``:material/...:`` icon codes (a
    colon), email addresses (an at sign) and ``www.`` names, also after an underscore. A word joiner follows
    each colon and at sign and splits ``www.``; the text reads the same. Character references such as
    ``&colon;`` are stopped by escaping the ampersand (escape_markdown), so they cannot decode into a colon."""
    return _WWW.sub(rf"\1{WORD_JOINER}.", text).replace(":", ":" + WORD_JOINER).replace("@", "@" + WORD_JOINER)


def escape_markdown(value: object) -> str:
    """Untrusted text made inert as Markdown, keeping its words: every Markdown special character
    (including ``&`` for entities and ``:`` for directives and URL schemes) is backslash-escaped,
    autolink and icon patterns are defused, and control characters are removed. Line breaks become
    Markdown hard breaks and leading spaces are dropped, so the text stays inside the line, list item or
    quote it is placed in."""
    text = _MARKDOWN_SPECIAL.sub(r"\\\1", defuse_autolinks(_CONTROL.sub("", str(value))))
    lines = (line.strip() for line in text.replace("\r", "").split("\n"))
    return "  \n".join(line for line in lines if line)


def _cell(value: object) -> str:
    """Escaped text for a table cell, on one line (a line break would end the table row)."""
    return escape_markdown(value).replace("  \n", " ")


def _quote(value: object) -> str:
    """Escaped text as a block quote, every line marked."""
    return "> " + escape_markdown(value).replace("  \n", "  \n> ")


def _code(value: object) -> str:
    """Text for inside a code span: nothing in a span is interpreted, so only what could end the span
    (a backtick) or the line is removed."""
    return re.sub(r"\s+", " ", _CONTROL.sub("", str(value)).replace("`", "")).strip()


def inline_code(value: object) -> str:
    """Untrusted text for inside a Markdown code span, on one line (for the claims page)."""
    return _code(value)


def _cell_code(value: object) -> str:
    """A code span inside a table cell: a pipe would still end the cell, so it is escaped as well."""
    return _code(value).replace("|", "\\|")

_SOURCE_LABELS = {
    "claim_record": "claim record",
    "deterministic_check": "rule-based",
    "policy_document": "policy wording",
    "model_suggestion": "AI suggestion",
}
_ASCII = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                        "…": "...", " ": " ", "§": "s."})


def _ascii(text: str) -> str:
    return text.translate(_ASCII).encode("ascii", "replace").decode("ascii")


def _wrap(text: str, indent: str = "    ") -> list[str]:
    return textwrap.wrap(_ascii(text), width=100, initial_indent=indent, subsequent_indent=indent) or [indent]


def _mode_line(report: ClaimReviewReport) -> str:
    generation = report.generation
    if generation.mode == "llm_assisted":
        return f"LLM-assisted ({generation.model}, prompt {generation.prompt_version}, " \
               f"{len(generation.tool_calls)} tool call(s), {generation.total_time_ms / 1000:.1f} s)"
    reason = f" - fallback: {generation.fallback_reason}" if generation.fallback_reason else ""
    return f"Deterministic (no LLM){reason}"


def render_text(report: ClaimReviewReport) -> str:
    lines = [
        "=" * 100,
        f"PRELIMINARY CLAIM REVIEW - STATUS: {report.status.upper()}",
        "=" * 100,
        f"Claim {report.claim_id} | policy {report.policy or 'UNKNOWN'} | incident {report.incident_type or 'unknown'} "
        f"| assessed as of {report.assessment_date.isoformat()}",
        f"Report {report.report_id} | {report.generated_at.strftime('%Y-%m-%d %H:%M UTC')} | {_ascii(_mode_line(report))}",
        "",
        f"SUMMARY ({_SOURCE_LABELS[report.summary_source]})",
        *_wrap(report.summary),
        "",
        f"DATA COMPLETENESS: {'complete' if report.data_complete else 'INCOMPLETE'} (rule-based)",
    ]
    for title, issues in (("Missing", report.missing_information), ("Invalid or inconsistent", report.invalid_information)):
        lines.append(f"  {title}:" + ("" if issues else " none"))
        for issue in issues:
            lines.append(f"   - {issue.field_path} [{issue.requirement}, {issue.status}] {_ascii(issue.detail)}")

    lines += ["", "CLAIMANT STATEMENTS (claim record - unverified)"]
    for statement in report.claimant_statements:
        lines += _wrap(statement.text)
        if statement.note:
            lines.append(f"    Note: {statement.note}")
    if not report.claimant_statements:
        lines.append("    none")

    lines += ["", "POLICY EXTRACTS (fictional policy wording, verbatim)"]
    for extract in report.policy_extracts:
        lines.append(f"  [{extract.citation_id}] {extract.title} - {extract.source_file} line {extract.line} "
                     f"({extract.retrieved_by.replace('_', ' ')})")
        lines += _wrap(extract.text, indent="      ")
    if not report.policy_extracts:
        lines.append("    none")

    lines += ["", "ASSISTANT OBSERVATIONS (AI suggestions - verify against the cited clauses)"]
    for observation in report.observations:
        lines += _wrap(f"- {observation.statement} [cites: {', '.join(observation.citations)}]")
    if not report.observations:
        lines.append("    none")

    lines += ["", "UNCERTAINTIES"]
    lines += [line for item in report.uncertainties for line in _wrap(f"- ({_SOURCE_LABELS[item.source]}) {item.text}")]

    lines += ["", "FOLLOW-UP QUESTIONS FOR THE CLAIMANT"]
    for question in report.follow_up_questions:
        lines += _wrap(f"- ({_SOURCE_LABELS[question.source]}) {question.question} - {question.reason}")
    if not report.follow_up_questions:
        lines.append("    none")

    lines += ["", "RECOMMENDED NEXT STEPS"]
    for number, step in enumerate(report.recommended_next_steps, start=1):
        lines += _wrap(f"{number}. ({_SOURCE_LABELS[step.source]}) {step.text}")

    lines += ["", "SAFETY AND GUARDRAILS"]
    for flag in report.safety_flags:
        lines += _wrap(f"- {flag.kind}{' @ ' + flag.location if flag.location else ''}: {flag.detail}")
    if not report.safety_flags:
        lines.append("    no safety flags")
    stats = report.generation.guardrails
    if report.generation.mode == "llm_assisted":
        lines.append(f"    Guardrails: {stats.draft_items} draft item(s), {stats.items_removed} removed; "
                     f"{stats.citations_valid}/{stats.citations_total} citations valid")

    if report.generation.tool_calls:
        lines += ["", "TOOL CALLS CHOSEN BY THE MODEL"]
        for call in report.generation.tool_calls:
            outcome = "ok" if call["ok"] else f"refused ({call['error_kind']})"
            lines.append(f"  {call['index']}. {call['tool']} {_ascii(json.dumps(call['arguments']))} -> {outcome}")

    lines += ["", *_wrap(report.disclaimer, indent=""), "=" * 100]
    return "\n".join(lines)


def render_markdown(report: ClaimReviewReport) -> str:
    """The report as Markdown. Headings, labels and layout are ours; every report value is escaped."""
    g, e = report.generation, escape_markdown
    lines = [
        f"# Preliminary claim review - {e(report.claim_id)}",
        "",
        f"> **Status: {e(report.status)}.** {e(report.disclaimer)}",
        "",
        "| | |",
        "|---|---|",
        f"| Report | {_cell(report.report_id)} ({report.generated_at.strftime('%Y-%m-%d %H:%M UTC')}) |",
        f"| Policy wording | {_cell(report.policy or 'not identified')} |",
        f"| Incident type | {_cell(report.incident_type or 'unknown')} |",
        f"| Assessment date | {report.assessment_date.isoformat()} |",
        f"| Mode | {_cell(_mode_line(report))} |",
        f"| Data completeness | {'complete' if report.data_complete else 'incomplete'} |",
        "",
        f"## Summary *({_SOURCE_LABELS[report.summary_source]})*",
        "",
        e(report.summary),
        "",
        "## Missing or invalid information *(rule-based)*",
        "",
    ]
    issues = [*report.missing_information, *report.invalid_information]
    if issues:
        lines += ["| Field | Status | Requirement | Detail |", "|---|---|---|---|"]
        lines += [f"| `{_cell_code(i.field_path)}` | {_cell(i.status)} | {_cell(i.requirement)} | {_cell(i.detail)} |"
                  for i in issues]
    else:
        lines.append("None.")
    lines += ["", "## Claimant statements *(unverified)*", ""]
    lines += [_quote(s.text) + (f"\n>\n> *{e(s.note)}*" if s.note else "") for s in report.claimant_statements] \
        or ["None."]
    lines += ["", "## Policy extracts *(fictional wording, verbatim)*", ""]
    for extract in report.policy_extracts:
        lines += [(f"**{e(extract.citation_id)} - {e(extract.title)}** "
                   f"(`{_code(extract.source_file)}` line {extract.line}, {e(extract.retrieved_by.replace('_', ' '))})"),
                  "", _quote(extract.text), ""]
    lines += ["## Assistant observations *(AI suggestions - verify against cited clauses)*", ""]
    lines += [f"- {e(o.statement)} *[{e(', '.join(o.citations))}]*" for o in report.observations] or ["None."]
    lines += ["", "## Uncertainties", ""]
    lines += [f"- *({_SOURCE_LABELS[u.source]})* {e(u.text)}" for u in report.uncertainties] or ["None."]
    lines += ["", "## Follow-up questions", ""]
    lines += [f"- *({_SOURCE_LABELS[q.source]})* {e(q.question)} - {e(q.reason)}" for q in report.follow_up_questions] \
        or ["None."]
    lines += ["", "## Recommended next steps", ""]
    lines += [f"{n}. *({_SOURCE_LABELS[s.source]})* {e(s.text)}" for n, s in enumerate(report.recommended_next_steps, 1)]
    lines += ["", "## Safety and guardrails", ""]
    lines += [f"- **{e(f.kind)}**{' (' + e(f.location) + ')' if f.location else ''}: {e(f.detail)}"
              for f in report.safety_flags] or ["No safety flags."]
    if g.tool_calls:
        lines += ["", "## Tool calls chosen by the model", "", "| # | Tool | Arguments | Result |", "|---|---|---|---|"]
        lines += [f"| {_cell(c['index'])} | `{_cell_code(c['tool'])}` | `{_cell_code(json.dumps(c['arguments']))}` | "
                  f"{'ok' if c['ok'] else 'refused: ' + _cell(c['error_kind'])} |" for c in g.tool_calls]
    return "\n".join(lines) + "\n"
