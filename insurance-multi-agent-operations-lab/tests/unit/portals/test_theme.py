"""The portals' visual system (2026-11-15): static, code-owned styling and readable colours.

The redesign adds one stylesheet and new badges. These tests pin the safety properties that make
that acceptable: no untrusted text can reach HTML, the stylesheet cannot load or run anything, and
the colours meet the contrast they are chosen for.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from ops_lab.portals import theme, ui

PORTAL_SOURCES = sorted(Path(theme.__file__).parent.glob("*.py"))


def _luminance(colour: str) -> float:
    def channel(value: int) -> float:
        c = value / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast(a: str, b: str) -> float:
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("portal", sorted(theme.ACCENTS))
def test_the_stylesheet_is_static_css_and_cannot_load_or_run_anything(portal: str) -> None:
    css = theme.stylesheet(portal)
    assert css.startswith("<style>") and css.endswith("</style>") and css.count("<") == 2
    for banned in ("<script", "javascript:", "url(", "@import", "expression(", "behavior:"):
        assert banned not in css.lower()
    assert theme.ACCENTS[portal] in css


def test_the_stylesheet_takes_no_free_text_and_refuses_a_non_colour_constant(monkeypatch) -> None:
    assert list(inspect.signature(theme.stylesheet).parameters) == ["portal"]  # a key, never page text
    with pytest.raises(KeyError):
        theme.stylesheet("marketing")
    monkeypatch.setattr(theme, "INK", "red}</style><script>alert(1)</script>")
    with pytest.raises(ValueError):
        theme.stylesheet("risk")


def test_an_unknown_panel_kind_is_refused() -> None:
    with pytest.raises(ValueError), theme.panel("decorative", "x"):
        pass


def test_only_the_theme_module_emits_html() -> None:
    for path in PORTAL_SOURCES:
        source = path.read_text(encoding="utf-8")
        assert "unsafe_allow_html" not in source, path.name
        assert "components.html" not in source and "components.v1" not in source, path.name
        if path.name != "theme.py":
            assert "st.html(" not in source, path.name


def test_accents_and_ink_are_readable() -> None:
    for accent in theme.ACCENTS.values():
        assert contrast(accent, "#FFFFFF") >= 4.5  # buttons, links and focus on white
    assert contrast(theme.INK, "#F4F6FA") >= 7  # reading text on the off-white ground
    assert contrast(theme.MUTED, "#FFFFFF") >= 4.5  # labels and captions
    for background, edge in theme.PANELS.values():
        assert contrast(theme.INK, background) >= 7  # text inside every tinted panel
        assert contrast(edge, background) >= 3  # the coloured edge that marks the panel's kind (non-text)


def test_severity_badges_use_the_reserved_colours() -> None:
    assert ui.severity_badge("critical") == ":red-badge[CRITICAL]"
    assert ui.severity_badge("high") == ":orange-badge[HIGH]"
    assert ui.severity_badge("medium") == ":yellow-badge[MEDIUM]"
    assert ui.severity_badge("low") == ":gray-badge[LOW]"


def test_effect_and_severity_labels_never_claim_that_code_verified_the_judgement() -> None:
    assert "does **not** verify that the classification, or the control, is right" in ui.EFFECT_NOTE

    class Finding:
        model_severity = "high"

    raised = ui.severity_source(Finding())
    assert "raised by code from high" in raised and "the model's effect classification" in raised
    Finding.model_severity = None
    assert "the model's rating" in ui.severity_source(Finding())
