"""The shared look of the generic app: the style of the cards and of the progress across the three steps, and the titles of the
steps. Only fixed text written here goes into the HTML of these functions (nothing a user typed, nothing read from a file): the
HTML is ours, so it can be shown with `unsafe_allow_html`. The colours are the theme's (panels/theme.py)."""
from __future__ import annotations

import streamlit as st

from .panels import theme

STEPS = [
    ("Step 1", "Site, period and credentials", "Choose a point at sea, anywhere in the world, and the years to cover; the sea-surface "
                                               "temperature is downloaded from Copernicus Marine with your credentials."),
    ("Step 2", "Your response series", "Upload the CSV of your measurements (or a test series with a known lag) and answer "
                                       "a few questions about it."),
    ("Step 3", "Run and read the result", "Every analysis your data allow, in sections, each with what it tested and its "
                                          "limits."),
]
STEP_ICONS = ("📍", "🧪", "📊")
OWN_BUTTON = "Use my own data"          # the landing's way into the three steps with a download; the texts that send there name it
STATUS_WORDS = {"done": "done", "current": "next", "todo": "to do"}

CSS = f"""<style>
.ccsu-hero {{background: linear-gradient(120deg, {theme.DEEP} 0%, {theme.OCEAN} 100%); color: white;
  border-radius: 14px; padding: 28px 32px 24px 32px; margin-bottom: 18px;}}
.ccsu-hero h1 {{color: white; font-size: 2.1rem; margin: 0 0 6px 0; padding: 0;}}
.ccsu-hero .ccsu-question {{font-size: 1.3rem; font-weight: 600; margin: 4px 0 10px 0;}}
.ccsu-hero p {{color: #f1f7fb; font-size: 1.02rem; margin: 0;}}
.ccsu-card {{background: white; border: 1px solid #dee2e6; border-radius: 12px; padding: 14px 16px; height: 100%;}}
.ccsu-card h4 {{margin: 0 0 4px 0; padding: 0; font-size: 1.05rem; color: {theme.DEEP};}}
.ccsu-card p {{margin: 0; font-size: 0.93rem; color: #343a40;}}
.ccsu-icon {{font-size: 1.6rem; line-height: 1.2;}}
.ccsu-grid {{display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; margin: 6px 0 14px 0;}}
.ccsu-steps {{display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; margin: 6px 0 14px 0;}}
.ccsu-progress {{display: flex; gap: 8px; margin: 4px 0 16px 0; flex-wrap: wrap;}}
.ccsu-progress div {{flex: 1 1 200px; border-radius: 10px; padding: 8px 12px; font-size: 0.92rem; border: 2px solid #dee2e6;
  background: white; color: #6c757d;}}
.ccsu-progress .ccsu-done {{border-color: {theme.RESPONSE_DARK}; color: {theme.RESPONSE_DARK};}}
.ccsu-progress .ccsu-current {{border-color: {theme.OCEAN}; color: {theme.DEEP}; font-weight: 600; background: #eaf4fb;}}
.ccsu-progress b {{display: block; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em;}}
[data-testid="stCaptionContainer"] {{color: {theme.CAPTION} !important; opacity: 1 !important;}}
</style>"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def cards(items, *, columns_css: str = "ccsu-grid") -> str:
    """The HTML of a grid of cards from (icon, title, text) triples: fixed text of the app only."""
    body = "".join(f'<div class="ccsu-card"><div class="ccsu-icon">{icon}</div><h4>{title}</h4><p>{text}</p></div>'
                   for icon, title, text in items)
    return f'<div class="{columns_css}">{body}</div>'


def progress_html(status: tuple[str, str, str]) -> str:
    """The three steps in a row, each marked done, next or to do."""
    parts = []
    for (step, title, _), icon, s in zip(STEPS, STEP_ICONS, status):
        mark = "✓ " if s == "done" else ""
        parts.append(f'<div class="ccsu-{s}"><b>{step} · {STATUS_WORDS[s]}</b>{mark}{icon} {title}</div>')
    return f'<div class="ccsu-progress">{"".join(parts)}</div>'


def step_title(n: int) -> None:
    step, title, _ = STEPS[n - 1]
    st.subheader(f"{STEP_ICONS[n - 1]} {step} — {title}", divider="blue")
