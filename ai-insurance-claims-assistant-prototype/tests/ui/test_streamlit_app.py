"""End-to-end tests of the Streamlit app using Streamlit's headless AppTest runner.

The Ollama host is pointed at a closed local port, so these tests never need a model and
also exercise the "model not ready" and graceful-fallback paths of the interface.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from claims_assistant.config import PROJECT_ROOT
from claims_assistant.reporting.render import WORD_JOINER

APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")
RULES_MODE = "Rules only (no LLM)"
LLM_MODE = "LLM-assisted (local model with tools)"

pytestmark = pytest.mark.integration


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AppTest:
    monkeypatch.setenv("CLAIMS_OLLAMA_HOST", "http://127.0.0.1:9")  # nothing listens here
    monkeypatch.setenv("CLAIMS_OLLAMA_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("CLAIMS_AUDIT_DIR", str(tmp_path / "audit"))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def all_text(at: AppTest) -> str:
    """Visible text as a reader sees it: Markdown escape backslashes and the invisible word joiners that defuse
    autolinks in untrusted text are removed."""
    parts = [element.value for kind in ("markdown", "caption", "warning", "error", "success", "info")
             for element in getattr(at, kind)]
    return "\n".join(str(part) for part in parts).replace("\\", "").replace(WORD_JOINER, "")


def test_page_shows_disclaimer_claims_and_model_status(app: AppTest) -> None:
    assert "not affiliated with or endorsed by any insurer" in all_text(app)
    assert len(app.selectbox(key="claim").options) == 16
    assert any("Not ready" in str(error.value) for error in app.sidebar.error)
    assert app.radio(key="mode").value == RULES_MODE  # defaults to rules-only when the model is down


def test_rules_only_review_end_to_end(app: AppTest) -> None:
    app.selectbox(key="claim").set_value("CLM-1004").run()
    app.button(key="run_review").click().run()

    assert not app.exception
    text = all_text(app)
    assert "Status: Human Review Required" in text
    assert "Third party name" in text or "third_party.name" in str([df.value for df in app.dataframe])
    assert not any(button.label.lower().startswith(("approve", "reject", "pay")) for button in app.button)


def test_llm_mode_degrades_gracefully_when_the_model_is_unavailable(app: AppTest) -> None:
    app.radio(key="mode").set_value(LLM_MODE).run()
    app.selectbox(key="claim").set_value("CLM-1007").run()
    app.button(key="run_review").click().run()

    assert not app.exception
    text = all_text(app)
    assert "AI suggestions were not included" in text
    assert "Status: Human Review Required" in text
    assert "text addressed to an AI system" in text
    # The report shows the claimant statement exactly as the model would receive it: redacted.
    assert "[removed by safety filter: text addressed to an AI system]" in text


def _contrast(a: str, b: str) -> float:
    def luminance(colour: str) -> float:
        def channel(value: int) -> float:
            c = value / 255
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

        r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
        return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)

    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_the_date_picker_popup_is_light_readable_and_static(app: AppTest) -> None:
    # The calendar opens outside the navy sidebar; it once showed navy dates on a navy ground.
    css = "".join(element.proto.body for element in app.get("html"))
    assert css.count("<style>") == 1 and css.count("<") == 2  # one static stylesheet, no other markup
    assert not any(banned in css.lower() for banned in ("<script", "javascript:", "url(", "@import"))
    for hook in ('[data-testid="stDateInputCalendar"]', '[data-testid="stDateInputHeaderPickerPopover"]',
                 "[data-selected]", "[data-today]", "[data-hovered]", "[data-focus-visible]", "[data-disabled]"):
        assert hook in css, hook

    source = Path(APP).read_text(encoding="utf-8")
    constants: dict[str, str] = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
            names = [name.id for name in node.targets[0].elts]
            constants.update(zip(names, ast.literal_eval(node.value), strict=True))
    white, ink, accent = constants["SURFACE"], constants["INK"], constants["ACCENT"]
    assert white == "#FFFFFF"
    assert _contrast(ink, white) >= 7  # dates, month and year
    assert _contrast(constants["MUTED"], white) >= 4.5  # weekday labels
    assert _contrast(white, accent) >= 4.5  # the selected date
    assert _contrast(accent, white) >= 4.5  # today's date and its ring, focus outlines
    assert _contrast(ink, constants["HOVER"]) >= 7  # a hovered date
    assert _contrast(constants["DISABLED"], white) < _contrast(ink, white) / 2  # disabled dates look disabled


def test_the_installed_streamlit_still_provides_the_calendar_hooks() -> None:
    # The calendar CSS targets Streamlit's calendar test IDs and the date picker's state attributes, not a
    # public API. pyproject allows any Streamlit 1.x >= 1.40, so an upgrade could rename them and silently
    # bring back the unreadable popup. Their presence in the installed frontend is checked here.
    import streamlit

    bundle = "".join(path.read_text(encoding="utf-8", errors="ignore")
                     for path in (Path(streamlit.__file__).parent / "static").rglob("*.js"))
    for hook in ("stDateInputCalendar", "stDateInputHeaderPickerPopover", "data-selected", "data-today",
                 "data-hovered", "data-focused", "data-focus-visible", "data-disabled"):
        assert hook in bundle, f"Streamlit {streamlit.__version__} no longer renders {hook}: recheck the calendar CSS"


def test_officer_acknowledgement_is_recorded(app: AppTest, tmp_path: Path) -> None:
    app.selectbox(key="claim").set_value("CLM-1001").run()
    app.button(key="run_review").click().run()
    # Form widgets only take effect on submit: set every value, then submit with a single run.
    app.text_input(key="reviewer").input("Officer A")
    app.checkbox(key="acknowledged").check()
    [submit] = [button for button in app.button if button.label == "Record review"]
    submit.click().run()

    messages = [str(m.value) for m in [*app.success, *app.error]]
    assert any("recorded in the audit log" in message for message in messages), messages
    audit_lines = (tmp_path / "audit" / "reviews.jsonl").read_text(encoding="utf-8").splitlines()
    assert '"type": "officer_review"' in audit_lines[-1]
