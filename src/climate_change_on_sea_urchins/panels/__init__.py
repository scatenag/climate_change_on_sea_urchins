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

SECTIONS = ("Data", "Time series", "Marine heatwaves", "Heatwaves and response", "Before / after", "Correlations",
            "Stationarity", "Regime shift", "Forecast")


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


def render_state(out: Path, state: dict) -> None:
    """One analysis in its section: the panel when it ran, otherwise why not."""
    st.markdown(f"**{state['label']}**")
    if state["status"] == "failed":
        st.error("This analysis failed: " + "; ".join(state["reasons"]))
        return
    if state["status"] == "not_applicable":
        st.info("Off for this study: " + "; ".join(state["reasons"]))
        return
    if state.get("tests") is not None:
        st.caption(f"Tests performed: {state['tests']}.")
    panel(state["id"]).render(out, state)
    for note in state.get("notes") or []:
        st.caption(note)
    if state.get("note"):
        st.caption(f"Choice fixed in this version: {state['note']}.")


DATA_PANELS = ("data", "heatwaves")      # not analyses: the dataset itself, first in their sections


def render_sections(out: Path, states: list[dict], *, key: str = "s3_section") -> None:
    """A choice of section (like the tabs of the dashboard of the case) and what is under it."""
    grouped = by_section(states)
    for name in reversed(DATA_PANELS):
        grouped[panel(name).SECTION].insert(0, {"id": name})
    names = [s for s in SECTIONS if grouped[s]]
    section = st.radio("Section", names, horizontal=True, key=key, label_visibility="collapsed")
    for state in grouped[section]:
        if state["id"] in DATA_PANELS:
            panel(state["id"]).render(out, None)
        else:
            render_state(out, state)
