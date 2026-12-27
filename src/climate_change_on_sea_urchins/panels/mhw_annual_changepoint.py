"""Panel of the change point of the annual heatwave series (QLR test that allows for autocorrelation):
`mhw_annual_changepoint.json`."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import theme

SECTION = "Marine heatwaves"
NAMES = {"total_mhw_days_only": "heatwave days per year",
         "composite_zscore_4_descriptors": "composite of the four yearly descriptors (z-score)"}
BAND = "rgba(231, 111, 81, 0.15)"


# What `changed` reads: the flag the analysis writes for each metric, today its bootstrap p against the level (the p after
# Bonferroni over the two metrics is said in the sentence). The card says it in these words: when the flag changes, so do they.
SIGNIFICANCE_WORDS = "bootstrap p of each series, not corrected over the series"


def changed(v: dict) -> bool:
    """Whether the analysis calls the change of level of one metric significant: its own flag, read by the sentence, the figure,
    the table and the card alike."""
    return bool(v["significant"])


def summary(v: dict) -> str:
    """The sentence of one metric, from its values. A break that is not significant is not given as a result."""
    name = NAMES[v["metric"]]
    if changed(v):
        before = v["years"][v["years"].index(v["break_year"]) - 1]
        return (f"{name.capitalize()}: a change of level after {before}, first year of the new level {v['break_year']} "
                f"(90% interval {v['ci90_lo_year']}–{v['ci90_hi_year']}); p = {v['bootstrap_p']:.3g} with {v['B']} bootstrap draws, "
                f"{v['p_bonferroni']:.3g} after Bonferroni over the two metrics.")
    return (f"{name.capitalize()}: no significant change of level (p = {v['bootstrap_p']:.3g} with {v['B']} bootstrap draws, "
            f"significance level {v['alpha']:g}).")


def figure(v: dict) -> go.Figure:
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
    lo, hi = res["years"]
    left = res["years_left_out"]
    declared = res.get("declared_years")
    within = f", within the years the study declares ({declared[0]}–{declared[1]})" if declared else ""
    text = (f"How to read it: every year from {lo} to {hi} that the daily sea-surface temperature covers in full{within}; a year "
            "without a heatwave counts 0.")
    if left:
        text += (f" Left out, because the temperature does not cover them in full: {', '.join(map(str, left))} "
                 f"({len(left)} year{'s' if len(left) > 1 else ''}).")
    return text


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: the sentence of each metric, and how many the analysis calls changed
    (`changed`, as the panel)."""
    variants = json.loads((out / "mhw_annual_changepoint.json").read_text())["variants"]
    return {"headline": " ".join(summary(v) for v in variants), "passing": sum(changed(v) for v in variants), "of": len(variants),
            "label": "annual heatwave series with a change of level", "corrected": False, "note": SIGNIFICANCE_WORDS}


def render(out: Path, state: dict) -> None:
    res = json.loads((out / "mhw_annual_changepoint.json").read_text())
    lo, hi = res["years"]
    st.markdown("*What this shows:* whether the yearly amount of heatwaves jumped to a new level at some point, with a test "
                "that knows that one year resembles the next.")
    for v in res["variants"]:
        st.write(summary(v))
        theme.show(figure(v), height=290, title=f"{NAMES[v['metric']].capitalize()}, {lo}–{hi}", key=f"mhw_annual_changepoint_{v['metric']}")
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
