"""The FMI platform's visual system for the department portals (presentation only).

Colours, type and the sidebar come from Streamlit's theme (``.streamlit/config.toml``, plus the
portal's accent passed by the launcher). This module adds what the theme cannot express: white
cards on the off-white ground, tinted panels that separate *who* produced a piece of information,
and the page header.

**Security.** The only HTML this package ever emits is :func:`stylesheet`: one static ``<style>``
block built from the constants below. It takes no free text, so no proposal, model or document
text can reach it. Every visible word is rendered by Streamlit's own escaped Markdown (``ui.esc``).
Styling hooks are the ``st-key-*`` classes Streamlit adds to containers created with a ``key``,
plus a few documented ``data-testid`` attributes, rather than generated class names.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager

import streamlit as st

# One accent per agent; everything else is shared. Hues stay in navy, blue and teal; red and amber
# are reserved for severity and warnings. Each accent passes 4.5:1 on white.
ACCENTS = {"business": "#0F766E", "risk": "#1E3A8A", "claims": "#0369A1"}
INK, MUTED, LINE, SURFACE = "#14213D", "#475467", "#D3DCE8", "#FFFFFF"

# Panel kinds: who produced the information inside.
PANELS = {
    "ai": ("#EFF5FF", "#1D4ED8"),      # written by a model
    "code": ("#ECFDF3", "#067647"),    # checked or computed by deterministic code
    "judge": ("#FFFAEB", "#B54708"),   # open for human judgement, model uncertainty
    "human": ("#F0F4FF", "#1E3A8A"),   # a human decision
    "alert": ("#FEF3F2", "#B42318"),   # failures and blocked paths
}
_HEX = re.compile(r"^#[0-9A-F]{6}$")


def stylesheet(portal: str) -> str:
    """The static stylesheet for one portal. Every value is a constant of this module."""
    accent = ACCENTS[portal]
    colours = [accent, INK, MUTED, LINE, SURFACE, *(c for pair in PANELS.values() for c in pair)]
    if not all(_HEX.fullmatch(c) for c in colours):  # constants only: guard against an edit slipping in
        raise ValueError("theme colours must be #RRGGBB constants")
    panels = "\n".join(
        f'[class*="st-key-panel-{kind}"]{{background:{bg} !important;border-left:4px solid {edge} !important;}}'
        for kind, (bg, edge) in PANELS.items())
    return f"""<style>
[data-testid="stMainBlockContainer"]{{max-width:1320px;padding-top:1.75rem;padding-bottom:4rem;}}
[class*="st-key-hero"]{{background:{SURFACE};border:1px solid {LINE};border-top:4px solid {accent};
  border-radius:12px;padding:.9rem 1.25rem .8rem 1.25rem;box-shadow:0 1px 2px rgba(16,24,40,.05);}}
[class*="st-key-hero"] h2{{padding:0;margin:0;}}
[class*="st-key-card"]{{background:{SURFACE} !important;box-shadow:0 1px 2px rgba(16,24,40,.05);}}
[class*="st-key-panel-"]{{border-radius:10px;padding:.85rem 1.1rem;}}
{panels}
[data-testid="stMetric"]{{background:{SURFACE};box-shadow:0 1px 2px rgba(16,24,40,.05);}}
[data-testid="stMetricLabel"] p{{font-size:.875rem;color:{MUTED};font-weight:500;white-space:normal;}}
[data-testid="stMetricLabel"] div{{overflow:visible;}}
[data-testid="stMetricLabel"]{{min-height:2.25rem;align-items:flex-start;}}
[data-testid="stExpander"] details{{background:{SURFACE};}}
[data-testid="stSidebar"] [role="radiogroup"] label{{padding:.45rem .6rem;border-radius:8px;width:100%;margin:0;}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{{background:rgba(255,255,255,.07);}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){{background:rgba(125,211,252,.16);}}
[data-testid="stSidebar"] [role="radiogroup"]{{gap:.15rem;}}
@media (max-width: 900px){{[class*="st-key-hero"]{{padding:.9rem 1rem;}}
  [data-testid="stMainBlockContainer"]{{padding-top:4rem;}}}}
</style>"""


def apply(portal: str) -> None:
    """Add the portal's stylesheet to the page (a style-only element takes no space)."""
    st.html(stylesheet(portal))


@contextmanager
def card(key: str) -> Iterator[None]:
    """A white bordered card. ``key`` must be unique on the page."""
    with st.container(border=True, key=f"card-{key}"):
        yield


@contextmanager
def panel(kind: str, key: str) -> Iterator[None]:
    """A tinted panel saying who produced its content: ai, code, judge, human or alert."""
    if kind not in PANELS:
        raise ValueError(f"unknown panel kind {kind!r}")
    with st.container(key=f"panel-{kind}-{key}"):
        yield


def section(title: str, caption: str | None = None) -> None:
    """A section heading (code-owned text only) with an optional caption."""
    st.markdown(f"#### {title}")
    if caption:
        st.caption(caption)


LEGEND = (":blue-badge[:material/smart_toy: Written by an AI agent] "
          ":green-badge[:material/verified: Checked by code] "
          ":orange-badge[:material/rate_review: Needs human judgement] "
          ":primary-badge[:material/gavel: Human decision]")
