"""Panel of the stationarity tests (ADF and KPSS) of the engine: `stationarity_results.json`."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

SECTION = "Stationarity"
COLORS = {"stationary": "#d8f3dc", "non-stationary": "#ffd6d6", "uncertain": "#fff3bf"}


def table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        if "error" in r:
            rows.append({"series": r["variable"], "values": r["n"], "ADF p": None, "KPSS p": None, "verdict": "not tested"})
        else:
            rows.append({"series": r["variable"], "values": r["n"], "ADF p": r["adf_p"], "KPSS p": r["kpss_p"], "verdict": r["conclusion"]})
    return pd.DataFrame(rows)


def summary(results: list[dict]) -> str:
    tested = [r for r in results if "error" not in r]
    if not tested:
        return "No series had enough values to be tested."
    by = {k: [r["variable"] for r in tested if r["conclusion"] == k] for k in ("stationary", "non-stationary", "uncertain")}
    parts = [f"{len(v)} {k} ({', '.join(v)})" for k, v in by.items() if v]
    return f"Of {len(tested)} series tested: " + "; ".join(parts) + "."


def render(out: Path, state: dict) -> None:
    results = json.loads((out / "stationarity_results.json").read_text())
    st.write(summary(results))
    t = table(results)
    st.dataframe(t.style.map(lambda v: f"background-color: {COLORS[v]}" if v in COLORS else "", subset=["verdict"])
                 .format({"ADF p": "{:.3g}", "KPSS p": "{:.3g}"}, na_rep="—"), hide_index=True, use_container_width=True)
    st.caption("A series is called stationary when ADF rejects a unit root (p < 0.05) and KPSS does not reject stationarity "
               "(p > 0.05); non-stationary when both say the opposite; uncertain when they disagree. A non-stationary series "
               "(a trend, a level shift) makes correlations between raw series misleading: that is why the lag analyses use "
               "differences or anomalies. Each p is read on its own; KPSS p values are bounded by its table (0.01 to 0.1).")
