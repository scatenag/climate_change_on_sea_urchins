"""Panel of the change point of the response (QLR test that allows for autocorrelation): `changepoint_response.json`."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import glossary
from . import theme

SECTION = "Regime shift"
BAND = "rgba(42, 157, 143, 0.15)"


def _unit(unit: str | None) -> str:
    return f" {unit}" if unit and unit != "1" else ""


def summary(part: dict, label: str, unit: str | None, adverse_direction: str) -> str:
    """The sentence of one tested sequence, from its values. A break that is not significant is not given as a result."""
    if part["significant"]:
        worse = "lower" if adverse_direction == "decrease" else "higher"
        toward = "worse" if part["toward_adverse"] else "better"
        return (f"The {label} changed level between {part['last_before_date']} and {part['break_date']} (90% interval of the "
                f"position: {part['ci90_lo_date']} to {part['ci90_hi_date']}), p {theme.fmt_p(part['p_value'])} with {part['B']} bootstrap "
                f"draws. Mean before {part['mean_before']:.3g}{_unit(unit)}, after {part['mean_after']:.3g}{_unit(unit)}: a change "
                f"toward {toward} values, since a {worse} {label} is worse.")
    return (f"No significant change of level in the {label}: p {theme.fmt_p(part['p_value'])} with {part['B']} bootstrap draws "
            f"(significance level {part['alpha']:g}). The best split the test tried is not a result and is not shown.")


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: the sentence of the monthly series (the primary test); one primary and
    one secondary test, not counted against a correction for many tests."""
    res, run = json.loads((out / "changepoint_response.json").read_text()), json.loads((out / "run.json").read_text())["parameters"]
    monthly = res["monthly_series"]
    head = (f"Monthly series not tested: {monthly['not_performed']}." if "not_performed" in monthly
            else summary(monthly, run["response_label"], run["response_unit"], run["adverse_direction"]))
    return {"headline": head, "passing": None,
            "note": "not counted: one primary test (the monthly series) and one secondary, no correction for many tests"}


def ordinal_note(part: dict) -> str:
    """What the sequence of the individual determinations can say, from its counts."""
    if part.get("n_tied"):
        return (f"{part['n_tied']} of the {part['n']} determinations share their date with another one; their order inside a "
                f"date is that of the file, so in this sequence only the year of a break can be read, not its month.")
    return f"The {part['n']} determinations all have different dates: their order is that of time."


PLACE = ("break_date", "ci90_lo_date", "ci90_hi_date")


def values_row(name: str, part: dict) -> dict:
    """The row of the table of test values; the place of a break that is not significant is left empty, as in the sentence."""
    row = {"sequence": name, **{k: part.get(k) for k in ("n", "phi", "F_max", "p_value", *PLACE, "B", "seed", "trim")}}
    if not part["significant"]:
        row.update({k: None for k in PLACE})
    return row


def figure(part: dict, label: str, unit: str | None, *, markers_only: bool = False) -> go.Figure:
    dates = pd.to_datetime(part["dates"])
    fig = go.Figure(go.Scatter(x=dates, y=part["values"], mode="markers" if markers_only else "lines+markers", name=label,
                               line=dict(color=theme.RESPONSE, width=1.2), marker=dict(size=5 if markers_only else 6, color=theme.RESPONSE)))
    if part["significant"]:
        lo, hi, br = (pd.Timestamp(part[k]) for k in ("ci90_lo_date", "ci90_hi_date", "break_date"))
        fig.add_shape(type="rect", xref="x", yref="paper", x0=lo, x1=hi, y0=0, y1=1, fillcolor=BAND, line_width=0, layer="below")
        fig.add_shape(type="line", xref="x", yref="paper", x0=br, x1=br, y0=0, y1=1, line=dict(color=theme.BAD, width=2, dash="dash"))
        k = part["break_index"]
        for xs, m, name in ((dates[:k], part["mean_before"], "mean before"), (dates[k:], part["mean_after"], "mean after")):
            fig.add_trace(go.Scatter(x=[xs.min(), xs.max()], y=[m, m], mode="lines", name=name, line=dict(color=theme.DEEP, width=2.5)))
    fig.update_yaxes(title_text=f"{label}{f' ({unit})' if unit and unit != '1' else ''}")
    return fig


def render(out: Path, state: dict) -> None:
    res = json.loads((out / "changepoint_response.json").read_text())
    run = json.loads((out / "run.json").read_text())["parameters"]
    label, unit, direction = run["response_label"], run["response_unit"], run["adverse_direction"]
    st.markdown(f"*What this shows:* whether the {label} jumped from one level to another at some point, with a test that "
                "knows that neighbouring months resemble each other (a plain test would find breaks too easily).")
    monthly, ordinal = res["monthly_series"], res["ordinal_sequence"]
    if "not_performed" in monthly:
        st.info(f"Monthly series not tested: {monthly['not_performed']}.")
    else:
        if monthly["significant"]:
            c1, c2, c3 = st.columns(3)
            c1.metric("Break", f"{monthly['last_before_date'][:7]} → {monthly['break_date'][:7]}", help=glossary.definition("Change point"))
            c2.metric("Bootstrap p", theme.p_text(monthly['p_value']), help=glossary.help_for("Bootstrap p"))
            c3.metric("Mean before → after", f"{monthly['mean_before']:.3g} → {monthly['mean_after']:.3g}{_unit(unit)}")
        st.write(summary(monthly, label, unit, direction))
        theme.show(figure(monthly, label, unit), height=330, title=f"{label}, months with a measurement", key="changepoint_monthly")
        gaps = monthly.get("months_without_measurement", 0)
        st.caption("How to read it: the points are the monthly values; when the break is significant, the dashed line marks the "
                   "first value of the new level, the shaded band the 90% interval of its position and the thick lines the means on each "
                   f"side. The test removes the month-to-month memory first (lag-1 coefficient φ = {monthly['phi']:.2f}). "
                   + (f"{gaps} months between the first and the last have no measurement: φ is between successive measurements, "
                      "not between calendar months. " if gaps else "")
                   + "A series that changes gradually can also be split in two by this test: a break is a step, not a cause.")
    st.markdown("**Secondary check: the individual determinations in sequence**")
    if "not_performed" in ordinal:
        st.caption(f"Not tested: {ordinal['not_performed']}.")
    else:
        st.write(summary(ordinal, label, unit, direction))
        st.caption(ordinal_note(ordinal))
        theme.show(figure(ordinal, label, unit, markers_only=True), height=280, key="changepoint_ordinal")
    rows = [values_row(name, part) for name, part in (("monthly (primary)", monthly), ("determinations (secondary)", ordinal))
            if "not_performed" not in part]
    if rows:
        with st.expander("Test values"):
            t = pd.DataFrame(rows)
            theme.dataframe(t)
            st.download_button("Download (CSV)", t.to_csv(index=False).encode(), "changepoint.csv", "text/csv", key="changepoint_download")
