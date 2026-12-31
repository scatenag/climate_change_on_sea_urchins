"""The panels of the results page (milestone M1.9): one module per analysis of the engine, named after its registry id, with

    SECTION: str                      one of SECTIONS
    render(out: Path, state: dict)    draws the analysis from its files in `out` and its state in analyses.json

A panel reads only the files of its analysis and the state; every sentence it shows comes from the values (never a fixed
conclusion), and it never shows a word of the case the tool was born from. The sections follow the order of the dashboard of
the sea-urchin case, so a reader of one finds the same things in the other. `data` and `heatwaves` (the dataset itself) are
not analyses: their panels read the dataset folder the command writes.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import streamlit as st

from .. import analyses
from ..study_frames import SHOWN_NOTE_KINDS

SECTIONS = ("Data", "Time series", "Marine heatwaves", "Heatwaves and response", "Heat dose", "Before / after", "Chemistry",
            "Correlations", "Stationarity", "Regime shift", "Forecast")
SECTION_ICONS = {"Data": "🗂️", "Time series": "📈", "Marine heatwaves": "🌡️", "Heatwaves and response": "⏱️", "Heat dose": "🔥",
                 "Before / after": "⚖️", "Chemistry": "⚗️", "Correlations": "🔗", "Stationarity": "〰️", "Regime shift": "🔀",
                 "Forecast": "🔮"}
TECHNICAL_NOTES = "Technical notes"
FIXED_CHOICE = "Choice fixed in this version: {}."
# Where the user turns on an analysis that runs only when the study asks for it (analyses.DECLARED_REASON): the page says the way,
# the reason of analyses.json (which names the field of the study file) goes to the technical notes.
FORECAST_WAY = "Step 2 → Advanced options → Forecast"      # one wording wherever the way is said (a test ties it to step 2)
TURN_ON = {"forecast": f"{FORECAST_WAY} (“Project the response under scenarios that I declare”)"}
# What the card and the section of such an analysis say when that is its only reason (PROVISIONAL, the methodologist's wording,
# with the way said as everywhere else).
OFF_HINT_FORECAST = f"Off: declare it in {FORECAST_WAY} (variables, horizon, scenarios)"
OFF_HINTS = {"forecast": OFF_HINT_FORECAST}


def panel(analysis_id: str):
    """The panel module of an analysis, or None when it has none."""
    try:
        return importlib.import_module(f"{__name__}.{analysis_id}")
    except ModuleNotFoundError as e:
        if e.name != f"{__name__}.{analysis_id}":
            raise
        return None


def by_section(states: list[dict]) -> dict[str, list[dict]]:
    """The analyses that ran, failed or are off, under the section of their panel (in the order of SECTIONS); an analysis with
    no panel is under no section (the table of all analyses lists it)."""
    out = {s: [] for s in SECTIONS}
    for state in states:
        module = panel(state["id"])
        if module is not None and state["id"] not in DATA_PANELS and state["status"] in ("runs", "failed", "not_applicable"):
            out[module.SECTION].append(state)
    return out


def user_reason(reason: str) -> str:
    """A reason of analyses.json as the page says it: for an analysis that runs only when the study asks for it, how to ask."""
    for part, how in TURN_ON.items():
        if reason == analyses.DECLARED_REASON.format(part):
            return f"it runs only when you ask for it: {how}"
    return reason


def off_hint(state: dict) -> str | None:
    """For an analysis that is off only because the study does not ask for it, where to ask for it (OFF_HINTS); else None."""
    hint = OFF_HINTS.get(state.get("id"))
    reasons = state.get("reasons") or []
    if (state.get("status") != "not_applicable" or hint is None or not reasons
            or any(r != analyses.DECLARED_REASON.format(state["id"]) for r in reasons)):
        return None
    return hint


def _notes(state: dict) -> list[tuple[str, str]]:
    """(note, kind) for every note the analysis wrote (analyses.json `notes` and `note_kinds`; a note without a kind is
    provenance), then the note of the registry with its kind."""
    notes = list(state.get("notes") or [])
    kinds = list(state.get("note_kinds") or [])
    out = [(n, kinds[i] if i < len(kinds) else "provenance") for i, n in enumerate(notes)]
    if state.get("note"):
        out.append((state["note"], state.get("note_kind") or "choice"))
    return out


def shown_notes(state: dict) -> list[tuple[str, str]]:
    """The notes shown with the panel, by their declared kind: what the data did not allow or is approximate, what the analysis
    assumes, what was picked among many (study_frames.SHOWN_NOTE_KINDS). Only for an analysis that ran."""
    if state.get("status") != "runs":
        return []
    return [(n, k) for n, k in _notes(state) if k in SHOWN_NOTE_KINDS]


def technical_notes(state: dict) -> list[str]:
    """The footnotes about how the result is made, in one place: the provenance notes the analysis wrote, the choice this
    version fixes for it, the reasons of analyses.json the page says in other words, and, for an analysis that did not run,
    every note of the registry."""
    shown = shown_notes(state)
    notes = [FIXED_CHOICE.format(n) if k == "choice" else n for n, k in _notes(state) if (n, k) not in shown]
    notes += [f"Recorded reason: {r}." for r in state.get("reasons") or [] if user_reason(r) != r]
    return notes


def show_technical_notes(notes: list[str]) -> None:
    if notes:
        with st.expander(TECHNICAL_NOTES):
            st.markdown("\n".join(f"- {n}" for n in notes))


def show_notes(state: dict) -> None:
    """The notes shown with the panel: an exploratory one as a warning, the others as a caption."""
    for note, kind in shown_notes(state):
        if kind == "exploratory":
            st.warning(f"Exploratory: {note}.")
        else:
            st.caption(f"Note: {note}.")


def render_state(out: Path, state: dict, *, title: bool = True) -> None:
    """One analysis in its section: the panel when it ran, otherwise why not; the notes of its data and assumptions under it,
    its technical notes folded."""
    if title:
        st.markdown(f"**{state['label']}**")
    if state["status"] == "failed":
        st.error("This analysis failed: " + "; ".join(state["reasons"]))
        return
    if state["status"] == "not_applicable":
        st.info(off_hint(state) or "Off for this study: " + "; ".join(user_reason(r) for r in state["reasons"]))
        show_technical_notes(technical_notes(state))
        return
    if state.get("tests") is not None:
        st.caption(f"Tests performed: {state['tests']}.")
    panel(state["id"]).render(out, state)
    show_notes(state)
    show_technical_notes(technical_notes(state))


CORRECTED = "significant after the correction for many tests"
NOT_AVAILABLE = "headline not available: {}"


def glance_of(analysis_id: str, out: Path) -> dict:
    """What the panel of an analysis gives the results at a glance (its `glance(out)`: the headline, and what it counts); an
    error is kept, never dropped: {"error": "<type>: <message>"}."""
    module = panel(analysis_id)
    if module is None or not hasattr(module, "glance"):
        return {}
    try:
        return module.glance(out)
    except Exception as e:                       # shown on the card and on the label, never filtered out
        return {"error": f"{type(e).__name__}: {e}"}


def count_line(g: dict) -> str:
    """What the card and the label of an analysis say of it, from its panel's `glance`: exploratory or not, how many of what
    it counts pass (and how), its note; or why its headline is not available."""
    if g.get("error"):
        return NOT_AVAILABLE.format(g["error"])
    parts = ["exploratory"] if g.get("exploratory") else []
    if g.get("passing") is not None:
        parts.append(f"{g['passing']} of {g['of']} {g['label']} " + (CORRECTED if g.get("corrected") else "significant"))
    if g.get("note"):
        parts.append(g["note"])
    return " · ".join(parts)


def expander_label(state: dict, out: Path) -> str:
    """The label of an analysis folded in its section: its name, and what its card says of it (exploratory, its count), or that
    it is off or failed."""
    status = state.get("status")
    if status == "runs":
        tail = count_line(glance_of(state["id"], out))
    else:
        tail = {"not_applicable": "off for this study", "failed": "failed"}.get(status, status)
    return f"**{state['label']}**" + (f" — {tail}" if tail else "")


DATA_PANELS = ("data", "heatwaves")      # not analyses: the dataset itself, first in their sections


def _open_section(key: str, section: str) -> None:
    st.session_state[key] = section


def glance_text(card: dict) -> str:
    """What a card of the results at a glance says, from `glance.section_cards`: the analyses that ran, are off or failed, the
    tests they performed, and one line per analysis that ran (`count_line`)."""
    if not card["ran"] and not card["off"] and not card["failed"]:
        return "The data the analyses start from: no test."
    parts = [f"**{card['ran']}** {'analysis' if card['ran'] == 1 else 'analyses'} ran"]
    if card["off"]:
        parts.append(f"{card['off']} off")
    if card["failed"]:
        parts.append(f"{card['failed']} failed")
    text = " · ".join(parts)
    if card["tests"]:
        text += f"  \n**{card['tests']}** tests"
    lines = [f"- *{label}*: {line}" for label, line in card["lines"] if line]
    return text + ("\n\n" + "\n".join(lines) if lines else "")


def render_glance(out: Path, grouped: dict[str, list[dict]], key: str) -> None:
    """The results at a glance: one card per section, from analyses.json and the panels' own `glance`; a card's button opens
    its section below."""
    from . import glance
    st.markdown("#### Results at a glance")
    st.caption("One card per section: how many analyses ran, the tests they performed and, for each analysis, how many of the "
               "results it counts are significant after its correction for many tests (or why it counts none), then the first "
               "sentence of the section, whole. No result is picked as the main one: open a section for what each analysis "
               "found and its limits.")
    cards = glance.section_cards(out, grouped)
    columns = st.columns(3)
    for i, card in enumerate(cards):
        with columns[i % 3].container(border=True):
            st.markdown(f"**{SECTION_ICONS[card['section']]} {card['section']}**")
            st.markdown(glance_text(card))
            if card["headline"]:
                st.caption(card["headline"])
            st.button("Open this section", key=f"{key}_open_{card['section']}", on_click=_open_section, args=(key, card["section"]))


def render_sections(out: Path, states: list[dict], *, key: str = "s3_section") -> None:
    """The results at a glance, a choice of section (like the tabs of the dashboard of the case) and what is under it. In a
    section with more than one analysis each one is folded under its name and what its card says of it, the first open."""
    grouped = by_section(states)
    for name in reversed(DATA_PANELS):
        grouped[panel(name).SECTION].insert(0, {"id": name})
    render_glance(out, grouped, key)
    names = [s for s in SECTIONS if grouped[s]]
    section = st.radio("Section", names, horizontal=True, key=key, label_visibility="collapsed")
    entries = grouped[section]
    analyses_here = [e for e in entries if e["id"] not in DATA_PANELS]
    for e in entries:
        if e["id"] in DATA_PANELS:
            panel(e["id"]).render(out, None)
    if len(analyses_here) == 1:
        render_state(out, analyses_here[0])
        return
    for i, state in enumerate(analyses_here):
        with st.expander(expander_label(state, out), expanded=i == 0):
            render_state(out, state, title=False)
