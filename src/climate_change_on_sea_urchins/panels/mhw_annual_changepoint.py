"""Panel of the change point of the annual heatwave series (QLR test that allows for autocorrelation):
`mhw_annual_changepoint.json`."""
from __future__ import annotations

import calendar
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..study_frames import year_label
from . import theme

SECTION = "Marine heatwaves"
NAMES = {"total_mhw_days_only": "heatwave days per year",
         "composite_zscore_4_descriptors": "composite of the four yearly descriptors (z-score)"}
BAND = "rgba(231, 111, 81, 0.15)"


# What `changed` reads: the flag the analysis writes for each metric, its p after Bonferroni over the two metrics against α
# (the raw bootstrap p is said in the sentence). The card says it in these words: when the flag changes, so do they.
SIGNIFICANCE_WORDS = "after Bonferroni over the two metrics"


def changed(v: dict) -> bool:
    """Whether the analysis calls the change of level of one metric significant: its own flag, read by the sentence, the figure,
    the table and the card alike."""
    return bool(v["significant"])


def summary(v: dict, start_month: int = 1) -> str:
    """The sentence of one metric, from its values. A break is significant when its Bonferroni p over the two metrics is below α
    (`significant` in the file); one that is not is not given as a result. Years are heatwave years, written as
    `study_frames.year_label` does."""
    name, y = NAMES[v["metric"]], lambda year: year_label(year, start_month)
    if changed(v):
        before = v["years"][v["years"].index(v["break_year"]) - 1]
        span = (f"{v['ci90_lo_year']}–{v['ci90_hi_year']}" if start_month == 1 else
                f"{y(v['ci90_lo_year'])} to {y(v['ci90_hi_year'])}")
        return (f"{name.capitalize()}: a change of level after {y(before)}, first year of the new level {y(v['break_year'])} "
                f"(90% interval {span}); p = {v['bootstrap_p']:.3g} with {v['B']} bootstrap draws "
                f"({v['p_bonferroni']:.3g} after Bonferroni over the two metrics, below α).")
    return (f"{name.capitalize()}: no significant change of level (p = {v['bootstrap_p']:.3g} with {v['B']} bootstrap draws, "
            f"{v['p_bonferroni']:.3g} after Bonferroni over the two metrics, not below α = {v['alpha']:g}).")


def figure(v: dict, start_month: int = 1) -> go.Figure:
    days = v["metric"] == "total_mhw_days_only"
    trace = (go.Bar(x=v["years"], y=v["values"], marker_color=theme.HEAT, name=NAMES[v["metric"]]) if days else
             go.Scatter(x=v["years"], y=v["values"], mode="lines+markers", line=dict(color=theme.HEAT_DARK, width=2), name=NAMES[v["metric"]]))
    fig = go.Figure(trace)
    if changed(v):
        fig.add_shape(type="rect", xref="x", yref="paper", x0=v["ci90_lo_year"] - 0.5, x1=v["ci90_hi_year"] - 0.5, y0=0, y1=1,
                      fillcolor=BAND, line_width=0, layer="below")
        x = v["break_year"] - 0.5
        fig.add_shape(type="line", xref="x", yref="paper", x0=x, x1=x, y0=0, y1=1, line=dict(color=theme.DEEP, width=2, dash="dash"))
        before = [y for y in v["years"] if y < v["break_year"]]
        after = [y for y in v["years"] if y >= v["break_year"]]
        for ys in (before, after):
            vals = [val for y, val in zip(v["years"], v["values"]) if y in ys]
            m = sum(vals) / len(vals)
            fig.add_trace(go.Scatter(x=[ys[0] - 0.4, ys[-1] + 0.4], y=[m, m], mode="lines", showlegend=False,
                                     line=dict(color=theme.DEEP, width=2.5)))
    fig.update_yaxes(title_text="days" if days else "z-score")
    if start_month != 1:
        fig.update_xaxes(tickvals=v["years"], ticktext=[year_label(y, start_month) for y in v["years"]])
    return fig


PLACE = ("break_year", "ci90_lo_year", "ci90_hi_year")


def values_row(v: dict) -> dict:
    """The row of the table of test values; the place of a break that is not significant is left empty, as in the sentence."""
    row = {k: v[k] for k in ("metric", "year_range", "n", "phi", "F_max", *PLACE, "bootstrap_p", "p_bonferroni", "B", "seed", "trim")}
    if not changed(v):
        row.update({k: None for k in PLACE})
    return row


def years_caption(res: dict) -> str:
    """Which years the series has, from the file: every year the daily SST covers in full, and the ones left out."""
    start = res.get("year_start_month", 1)                 # a run before ADR-0026: calendar years
    y = lambda year: year_label(year, start)
    lo, hi = res["years"]
    left = res["years_left_out"]
    declared = res.get("declared_years")
    to = "–" if start == 1 else " to "
    within = f", within the years the study declares ({y(declared[0])}{to}{y(declared[1])})" if declared else ""
    text = (f"How to read it: every year from {y(lo)} to {y(hi)} that the daily sea-surface temperature covers in full{within}; a year "
            "without a heatwave counts 0.")
    if start != 1:
        text += (f" A year runs from {calendar.month_name[start]} to {calendar.month_name[start - 1]} and is named by the year "
                 "it starts in.")
    if left:
        text += (f" Left out, because the temperature does not cover them in full: {', '.join(y(x) for x in left)} "
                 f"({len(left)} year{'s' if len(left) > 1 else ''}).")
    return text


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: the sentence of each metric, and how many the analysis calls changed
    (`changed`, as the panel)."""
    res = json.loads((out / "mhw_annual_changepoint.json").read_text())
    variants, start = res["variants"], res.get("year_start_month", 1)     # the year start the panel reads
    return {"headline": " ".join(summary(v, start) for v in variants), "passing": sum(changed(v) for v in variants), "of": len(variants),
            "label": "annual heatwave series with a change of level", "corrected": True, "note": SIGNIFICANCE_WORDS}


def render(out: Path, state: dict) -> None:
    res = json.loads((out / "mhw_annual_changepoint.json").read_text())
    lo, hi = res["years"]
    start = res.get("year_start_month", 1)
    span = f"{lo}–{hi}" if start == 1 else f"{year_label(lo, start)} to {year_label(hi, start)}"
    st.markdown("*What this shows:* whether the yearly amount of heatwaves jumped to a new level at some point, with a test "
                "that knows that one year resembles the next.")
    for v in res["variants"]:
        st.write(summary(v, start))
        theme.show(figure(v, start), height=290, title=f"{NAMES[v['metric']].capitalize()}, {span}", key=f"mhw_annual_changepoint_{v['metric']}")
    st.caption(years_caption(res) + " When a break is significant, the dashed line marks the start of the first year of the new level, the band the 90% interval and the thick lines the "
               "means on each side. The composite averages the yearly z-scores of the number of events, the days, the highest "
               "intensity and the cumulative intensity (a year without an event has no intensity: its mean is over the other "
               "three). With a fixed climatology and a warming sea, heatwave days grow year after year: a test for one step can "
               "split a steady trend in two, so a break here can be a trend read as a step.")
    with st.expander("Test values"):
        t = pd.DataFrame([values_row(v) for v in res["variants"]])
        st.dataframe(t, hide_index=True, use_container_width=True)
        st.download_button("Download (CSV)", t.to_csv(index=False).encode(), "mhw_annual_changepoint.csv", "text/csv",
                           key="mhw_annual_changepoint_download")
