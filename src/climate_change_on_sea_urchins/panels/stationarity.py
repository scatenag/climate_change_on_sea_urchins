"""Panel of the stationarity tests (ADF and KPSS) of the engine: `stationarity_results.json`."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from . import theme

SECTION = "Stationarity"
COLORS = {"stationary": "#d8f3dc", "non-stationary": "#ffd6d6", "uncertain": "#fff3bf"}


def name(variable: str, response_label: str | None = None, response_unit: str | None = None) -> str:
    """A series of the tests in words, with its unit: the response (named by its label in the file) with the study's unit, a
    heatwave metric by name, a variable by the catalogue's name."""
    if response_label is not None and variable == response_label:
        return theme.with_unit(response_label, response_unit)
    return theme.with_unit(theme.series_name(variable, variable), theme.column_unit(variable))


def table(results: list[dict], response_label: str | None = None, response_unit: str | None = None) -> pd.DataFrame:
    """The verdict first and in words (a narrow screen keeps it in view; the colour only repeats it), the p values as numbers
    (`theme.styled` shows them), and why a series was not tested."""
    rows = []
    for r in results:
        period = f"{r['first']} → {r['last']}" if r.get("first") else "—"
        if "error" in r:
            rows.append({"verdict": f"not tested: {r['error']}", "series": name(r["variable"], response_label, response_unit),
                         "ADF p": None, "KPSS p": None, "months": r["n"], "period used": period})
        else:
            rows.append({"verdict": r["conclusion"], "series": name(r["variable"], response_label, response_unit),
                         "ADF p": r["adf_p"], "KPSS p": r["kpss_p"], "months": r["n"], "period used": period})
    return pd.DataFrame(rows, columns=["verdict", "series", "ADF p", "KPSS p", "months", "period used"])


def summary(results: list[dict]) -> str:
    tested = [r for r in results if "error" not in r]
    if not tested:
        return "No series had enough values to be tested."
    by = {k: [theme.series_name(r["variable"], r["variable"]) for r in tested if r["conclusion"] == k]
          for k in ("stationary", "non-stationary", "uncertain")}
    parts = [f"{len(v)} {k} ({', '.join(v)})" for k, v in by.items() if v]
    return f"Of {len(tested)} series tested: " + "; ".join(parts) + "."


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: its sentence; each series is classified on its own, nothing counted."""
    return {"headline": summary(json.loads((out / "stationarity_results.json").read_text())), "passing": None,
            "note": "not counted: each series is classified on its own (stationary, non-stationary or uncertain), with no "
                    "correction for many tests"}


def render(out: Path, state: dict) -> None:
    results = json.loads((out / "stationarity_results.json").read_text())
    p = json.loads((out / "run.json").read_text())["parameters"]
    st.write("Does each series keep the same mean and spread over time, or does it drift? " + summary(results))
    t = table(results, p["response_label"], p["response_unit"])
    st.dataframe(theme.styled(t).map(lambda v: f"background-color: {COLORS[v]}" if v in COLORS else "", subset=["verdict"]),
                 hide_index=True, use_container_width=True, placeholder=theme.MISSING,
                 column_config=theme.column_help(t) | {"verdict": st.column_config.TextColumn(width="large")})
    st.caption("Each series is tested on its longest run of consecutive months with a value (the period in the table). "
               "A series is called stationary when ADF rejects a unit root (p < 0.05) and KPSS does not reject stationarity "
               "(p > 0.05); non-stationary when both say the opposite; uncertain when they disagree. A non-stationary series "
               "(a trend, a level shift) makes correlations between raw series misleading: that is why the lag analyses use "
               "differences or anomalies. Each p is read on its own. The level is the conventional 0.05, independent of the study's "
               "α: the KPSS p is tabulated only between 0.01 and 0.10.")
