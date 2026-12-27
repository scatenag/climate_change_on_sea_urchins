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
        period = f"{r['first']} → {r['last']}" if r.get("first") else "—"
        if "error" in r:
            rows.append({"series": r["variable"], "months": r["n"], "period used": period, "ADF p": float("nan"),
                         "KPSS p": float("nan"), "verdict": "not tested"})
        else:
            rows.append({"series": r["variable"], "months": r["n"], "period used": period, "ADF p": r["adf_p"],
                         "KPSS p": float("nan") if r["kpss_p"] is None else r["kpss_p"],
                         "verdict": r["conclusion"]})
    return pd.DataFrame(rows)


def summary(results: list[dict]) -> str:
    tested = [r for r in results if "error" not in r]
    if not tested:
        return "No series had enough values to be tested."
    by = {k: [r["variable"] for r in tested if r["conclusion"] == k] for k in ("stationary", "non-stationary", "uncertain")}
    parts = [f"{len(v)} {k} ({', '.join(v)})" for k, v in by.items() if v]
    return f"Of {len(tested)} series tested: " + "; ".join(parts) + "."


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: its sentence; each series is classified on its own, nothing counted."""
    return {"headline": summary(json.loads((out / "stationarity_results.json").read_text())), "passing": None,
            "note": "not counted: each series is classified on its own (stationary, non-stationary or uncertain), with no "
                    "correction for many tests"}


def render(out: Path, state: dict) -> None:
    results = json.loads((out / "stationarity_results.json").read_text())
    st.write("Does each series keep the same mean and spread over time, or does it drift? " + summary(results))
    t = table(results)
    st.dataframe(t.style.map(lambda v: f"background-color: {COLORS[v]}" if v in COLORS else "", subset=["verdict"])
                 .format({"ADF p": "{:.3g}", "KPSS p": "{:.3g}"}, na_rep="—"), hide_index=True, use_container_width=True)
    st.caption("Each series is tested on its longest run of consecutive months with a value (the period in the table). "
               "A series is called stationary when ADF rejects a unit root (p < 0.05) and KPSS does not reject stationarity "
               "(p > 0.05); non-stationary when both say the opposite; uncertain when they disagree. A non-stationary series "
               "(a trend, a level shift) makes correlations between raw series misleading: that is why the lag analyses use "
               "differences or anomalies. Each p is read on its own. The level is the conventional 0.05, independent of the study's "
               "α: the KPSS p is tabulated only between 0.01 and 0.10.")
