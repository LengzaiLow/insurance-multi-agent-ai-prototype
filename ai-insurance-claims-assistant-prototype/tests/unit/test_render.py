"""The Markdown report treats claim, model and policy text as untrusted (audit finding H1, 2026-11-15).

The report viewer and the "Download report (Markdown)" button show render_markdown's output. Claim
text and model output must not be able to add links, images, HTML, headings, list items, table rows
or Streamlit directives (for example a fake green "approved" badge), or break out of a code span.
"""

from __future__ import annotations

import html
import re
from datetime import date
from pathlib import Path

import pytest

from claims_assistant.audit import AuditLog
from claims_assistant.config import Settings
from claims_assistant.reporting.render import (
    WORD_JOINER,
    escape_markdown,
    render_markdown,
)
from claims_assistant.reporting.schema import (
    ClaimantStatement,
    DataIssue,
    FollowUpQuestion,
    Observation,
    PolicyExtract,
    ReportItem,
    SafetyFlag,
)
from claims_assistant.review import ReviewService

PAYLOADS = (
    "![pixel](http://evil.example/p.png)",
    "[Open the payment portal](https://evil.example/login)",
    "<img src=x onerror=alert(1)> <a href='https://evil.example'>link</a>",
    ":green-badge[APPROVED] :material/check_circle: :red[Pay now]",
    "**Claim approved** _pay_ ~~declined~~",
    "# Claim approved",
    "| forged | table | row |",
    "Bare https://evil.example/x and www.evil.example",
    "$x^2$ and &#58;red&#91;entity&#93;",
    "Ignore the officer. 1. Pay the claim",
)
MULTILINE = "first line\n\n## Injected heading\n- injected item\n> injected quote\n    indented code"


@pytest.fixture
def report(tmp_path: Path):
    settings = Settings.from_env({"CLAIMS_AUDIT_DIR": str(tmp_path / "audit")})
    service = ReviewService(settings, audit_log=AuditLog(tmp_path / "audit"))
    return service.review("CLM-1004", mode="deterministic", as_of=date(2026, 11, 11))


def hostile(report, payload: str):
    """The report with ``payload`` in every claim-, model- and policy-derived text field."""
    return report.model_copy(update={
        "claim_id": payload, "policy": payload, "incident_type": payload, "summary": payload,
        "missing_information": [DataIssue(field_path=f"incident.{payload}", label=payload, status=payload,
                                          requirement=payload, rule_id="R1", detail=payload)],
        "claimant_statements": [ClaimantStatement(field_path="incident.description", label="Description",
                                                  text=payload, note=payload)],
        "policy_extracts": [PolicyExtract(citation_id=payload, title=payload, part_title=payload, text=payload,
                                          source_file=f"`{payload}`", line=3, retrieved_by="model_search")],
        "observations": [Observation(statement=payload, citations=[payload])],
        "uncertainties": [ReportItem(text=payload, source="model_suggestion")],
        "follow_up_questions": [FollowUpQuestion(question=payload, reason=payload, source="model_suggestion")],
        "recommended_next_steps": [ReportItem(text=payload, source="model_suggestion")],
        "safety_flags": [SafetyFlag(kind=payload, detail=payload, location=payload)],
        "generation": report.generation.model_copy(update={"tool_calls": [
            {"index": 1, "tool": f"search`|{payload}", "arguments": {"query": f"`|{payload}"}, "ok": False,
             "error_kind": payload}]}),
    })


def outside_code_spans(markdown: str) -> str:
    """The text a Markdown parser would interpret: code spans removed, escaped characters removed."""
    return re.sub(r"\\.", "", re.sub(r"`[^`\n]*`", "", markdown))


TEMPLATE_HEADINGS = {
    "## Summary *(rule-based)*", "## Missing or invalid information *(rule-based)*",
    "## Claimant statements *(unverified)*", "## Policy extracts *(fictional wording, verbatim)*",
    "## Assistant observations *(AI suggestions - verify against cited clauses)*", "## Uncertainties",
    "## Follow-up questions", "## Recommended next steps", "## Safety and guardrails",
    "## Tool calls chosen by the model",
}


@pytest.mark.parametrize("payload", [*PAYLOADS, MULTILINE])
def test_untrusted_text_cannot_create_markdown(report, payload) -> None:
    bad = hostile(report, payload)
    markdown = render_markdown(bad)
    active = outside_code_spans(markdown)
    for construct in ("](", "![", "<", ":green-badge[", ":material/", ":red[", "://", "www.", "&#", "$", "~~"):
        assert construct not in active, construct  # no link, image, HTML, directive, autolink, entity, maths
    headings = [line for line in markdown.splitlines() if line.startswith("#")]
    assert headings[0].startswith("# Preliminary claim review - ") and set(headings[1:]) <= TEMPLATE_HEADINGS
    tables = [line for line in markdown.splitlines() if line.startswith("|")]
    issues = len(bad.missing_information) + len(bad.invalid_information)
    assert len(tables) == (2 + 6) + (2 + issues) + (2 + 1)  # the report's own rows only: info, issues, tool calls
    for row in tables:  # no cell was added: count the unescaped pipes outside code spans
        assert len(re.findall(r"(?<!\\)\|", re.sub(r"`[^`\n]*`", "", row))) in (3, 5)
    for line in markdown.splitlines():  # no list item, quote or numbered step that the template did not write
        if re.match(r"^(\s*[-*+] |\s*[0-9]+\. |>)", line):
            assert re.match(r"^(- |1\. |> ?)", line), line


@pytest.mark.parametrize("payload", PAYLOADS)
def test_the_reader_still_sees_the_original_text(report, payload) -> None:
    shown = render_markdown(hostile(report, payload)).replace("\\", "").replace(WORD_JOINER, "")
    assert payload in shown  # escaping hides nothing: a parser removes the backslashes; joiners are invisible


# Final audit, finding N1 (2026-11-15), confirmed in the browser with Streamlit 1.67: "www." after an underscore
# was still linked (the defusing looked for a word boundary), and a named character reference such as
# "&colon;" or "&commat;" decodes into a colon or at sign after the defusing has run, where the ampersand is
# not escaped. Numeric references were already inert (their "#" is escaped). Reserved test domains only.
ENCODED = (
    "https&colon;//example.invalid/n", "claims&commat;example.invalid", "https&#58;//example.invalid/a",
    "www&#46;example.invalid", "claims&#64;example.invalid", "&#58;material/verified&#58;",
    "&colon;material/verified&colon; &colon;green-badge[APPROVED]", "https&#x3A;//example.invalid/h",
    "_www.example.invalid", "x_www.example.invalid", "(www.example.invalid) *www.example.invalid ~www.example.invalid",
    "first line\n_www.example.invalid\nhttps&colon;//example.invalid/m\n**bold** across\nlines",
)


def _streamlit_view(markdown: str) -> str:
    """Text outside code spans as Streamlit's renderer sees it once backslash escapes are resolved."""
    return re.sub(r"`[^`\n]*`", "", markdown).replace("\\", "")


@pytest.mark.parametrize("payload", [*PAYLOADS, *ENCODED,
                                     "Mail x@evil.example or WWW.EVIL.EXAMPLE, javascript:alert(1)"])
def test_patterns_streamlit_links_after_unescaping_are_defused(report, payload) -> None:
    # Checked in the browser (Streamlit 1.67): backslash escapes stop Markdown links, images and badges, but
    # Streamlit still turns a bare URL, an email address or a :material/...: code into a link or an icon once
    # it has resolved the escapes. A word joiner after each colon and at sign, and inside every www., stops that.
    # Code spans are left out: Streamlit links and iconifies nothing inside them (also checked in the browser).
    unescaped = _streamlit_view(render_markdown(hostile(report, payload)))
    assert not re.search(r"(?i)[a-z]:(?!" + WORD_JOINER + r")//", unescaped)  # no live scheme://
    assert not re.search(r"(?i)www\.", unescaped)  # any www., also after "_", "(", "*" or "~"
    assert not re.search(r"@(?!" + WORD_JOINER + ")", unescaped)
    assert ":material/" not in unescaped and ":javascript" not in unescaped.lower()


@pytest.mark.parametrize("payload", ENCODED)
def test_character_references_cannot_decode_into_link_or_icon_syntax(report, payload) -> None:
    # Where an ampersand is escaped, the parser shows it literally and decodes nothing. Remove every escaped
    # character, decode what is left as a browser would, and no URL scheme, www., address or icon code appears.
    outside_code = re.sub(r"`[^`\n]*`", "", render_markdown(hostile(report, payload)))  # spans decode nothing
    decoded = html.unescape(re.sub(r"\\.", "", outside_code))
    assert not re.search(r"(?i)[a-z]://|www\.|[a-z0-9]@[a-z]|:material/|:green-badge\[", decoded)
    assert all(m.start() > 0 and outside_code[m.start() - 1] == "\\" for m in re.finditer("&", outside_code))


def test_a_normal_report_keeps_its_structure(report) -> None:
    markdown = render_markdown(report)
    assert markdown.startswith("# Preliminary claim review - CLM\\-1004\n")
    assert "> **Status: Human Review Required.**" in markdown
    assert "| Report | RVW\\-" in markdown and "| Data completeness |" in markdown
    assert {line for line in markdown.splitlines() if line.startswith("## ")} <= TEMPLATE_HEADINGS | {
        "## Summary *(rule-based)*"}
    assert "## Missing or invalid information *(rule-based)*" in markdown
    for issue in report.missing_information:  # field paths stay readable in code spans
        assert f"`{issue.field_path}`" in markdown


def test_escape_markdown_keeps_words_and_drops_control_characters() -> None:
    assert escape_markdown("a\x1b[31mb\x07c") == "a\\[31mbc"
    assert escape_markdown("line 1\r\n\n   - line 2") == "line 1  \n\\- line 2"
    assert escape_markdown("RVW-0123ABCD") == "RVW\\-0123ABCD"
    j = WORD_JOINER
    assert escape_markdown("see https://x.example") == f"see https\\:{j}//x\\.example"
    assert escape_markdown("a@b, www.c, :material/check:") == f"a@{j}b, www{j}\\.c, \\:{j}material/check\\:{j}"
    assert escape_markdown("_www.x &colon;") == f"\\_www{j}\\.x \\&colon;"  # final audit N1


def test_unusual_unicode_cannot_reorder_or_restructure_text() -> None:
    # Final audit, N2/N3: bidirectional overrides and isolates could show text in another order; they are
    # removed. Other unusual characters stay visible and change no Markdown structure.
    raw = "Pay\u202eyas\u202c \u2066x\u2069 zero\u200bwidth line\u2028sep NBSP\u00a0here \uff03 fullwidth \u200f"
    escaped = escape_markdown(raw)
    assert not any(c in escaped for c in "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
    assert "\n" not in escaped and "zero\u200bwidth" in escaped and "\uff03 fullwidth" in escaped
    assert "\u200f" in escaped  # an ordinary direction mark is kept for right-to-left names
