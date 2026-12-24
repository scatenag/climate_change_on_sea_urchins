"""Panel of the stability of the negative controls: `negative_control.json`."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import theme

SECTION = "Before / after"


def _u(unit: str | None) -> str:
    return f" {unit}" if unit else ""


def summary(res: dict) -> str:
    """The sentence of the panel, from the values. "No change detected" only when every test performed has p at or above the
    level, and then with the smallest correlation the trend test could see."""
    alpha, unit, label = res["alpha"], res["control_unit"], res["control_label"]
    t = res["trend"]
    parts = [f"{res['n_with_control']} of {res['n_determinations']} determinations have the {label}.",
             f"Trend along the {t['against']}: ρ = {t['spearman_rho']:+.2f} (p = {t['spearman_p']:.2g})."]
    ps = [t["spearman_p"]]
    c = res["contrast"]
    if c is not None:
        parts.append(f"Before / after {c['split_date']}: mean {c['mean_pre']:.3g}{_u(unit)} → {c['mean_post']:.3g}{_u(unit)} "
                     f"(Mann-Whitney p = {c['mannwhitney_p']:.2g}; spread, Levene p = {c['levene_p']['median']:.2g}).")
        ps += [c["mannwhitney_p"], c["levene_p"]["median"]]
    for cp in res["changepoints"]:
        ps.append(cp["p_value"])
        if cp["significant"]:
            parts.append(f"Change point (trim {cp['trim']:g}): from {cp['break_date']}, mean {cp['mean_pre']:.3g} → "
                         f"{cp['mean_post']:.3g}{_u(unit)} (p = {cp['p_value']:.2g}).")
        else:
            parts.append(f"Change point (trim {cp['trim']:g}): none significant (p = {cp['p_value']:.2g}).")
    if all(p >= alpha for p in ps):
        r = t["min_detectable_r"]
        parts.append(f"No change detected at {alpha:g}. With {t['n']} determinations the trend test sees a correlation of about "
                     f"|ρ| ≥ {r:.2f} four times in five: a smaller drift can pass unnoticed, so this is no proof of stability.")
    else:
        parts.append(f"At least one test has p < {alpha:g}: the control moved, and part of a change of the response could come "
                     "from the method rather than from the organisms.")
    return " ".join(parts)


def figure(res: dict) -> go.Figure:
    s = res["series"]
    dates = pd.to_datetime(s["date"])
    fig = go.Figure()
    for i, (name, values) in enumerate(s["replicates"].items()):
        fig.add_trace(go.Scatter(x=dates, y=values, mode="markers", name="replicates" if i == 0 else name, legendgroup="rep",
                                 showlegend=i == 0, marker=dict(size=4, color=theme.NEUTRAL, opacity=0.6)))
    fig.add_trace(go.Scatter(x=dates, y=s["mean"], mode="lines+markers", name="mean of the replicates",
                             line=dict(color=theme.DEEP, width=1.2), marker=dict(size=5)))
    flags = (res["replicate_outliers"] or {}).get("flags") or []
    if flags:
        fig.add_trace(go.Scatter(x=pd.to_datetime([f["date"] for f in flags]),
                                 y=[f["replicate_values"][list(s["replicates"]).index(f["flagged_replicate"])] for f in flags],
                                 mode="markers", name="replicate far from the others", marker=dict(size=10, color=theme.BAD, symbol="x")))
    if res["contrast"] is not None:
        x = pd.Timestamp(res["contrast"]["split_date"])
        fig.add_shape(type="line", xref="x", yref="paper", x0=x, x1=x, y0=0, y1=1, line=dict(color=theme.HEAT, width=2, dash="dot"))
    for cp in res["changepoints"]:
        if cp["significant"]:
            x = pd.Timestamp(cp["break_date"])
            fig.add_shape(type="line", xref="x", yref="paper", x0=x, x1=x, y0=0, y1=1, line=dict(color=theme.BAD, width=2, dash="dash"))
    unit = f" ({res['control_unit']})" if res["control_unit"] else ""
    fig.update_yaxes(title_text=res["control_label"] + unit)
    return fig


def tests_table(res: dict) -> pd.DataFrame:
    rows = [{"test": "trend (Spearman)", "p": res["trend"]["spearman_p"], "value": f"ρ = {res['trend']['spearman_rho']:+.3f}"}]
    c = res["contrast"]
    if c is not None:
        rows += [{"test": f"before/after {c['split_date']}: level (Mann-Whitney)", "p": c["mannwhitney_p"],
                  "value": f"{c['mean_pre']:.3g} → {c['mean_post']:.3g} (n {c['n_pre']} / {c['n_post']})"},
                 {"test": f"before/after {c['split_date']}: spread (Levene, median)", "p": c["levene_p"]["median"],
                  "value": f"mean-centred p {c['levene_p']['mean']:.3g}, trimmed p {c['levene_p']['trimmed']:.3g}"}]
    for cp in res["changepoints"]:
        rows.append({"test": f"change point, QLR (trim {cp['trim']:g})", "p": cp["p_value"],
                     "value": f"best split {cp['break_date']}, φ = {cp['phi']:.2f}, B = {cp['B']}"})
    return pd.DataFrame(rows)


def render(out: Path, state: dict) -> None:
    res = json.loads((out / "negative_control.json").read_text())
    st.markdown(f"*What this shows:* whether the {res['control_label']} of the test stayed the same over the years. If the "
                "control drifts, part of a change of the response could come from the method, not from the organisms.")
    st.write(summary(res))
    theme.show(figure(res), height=340, title=f"{res['control_label'].capitalize()}, determination by determination",
               key="negative_control_series")
    st.caption("How to read it: grey points, the single replicates; the line, their mean for each determination, in the order of "
               f"{res['ordering']}. The dotted orange line is the split date the study declares; a dashed red line, a significant "
               "change point. Determinations with a control may not be a random subset: a test is usually kept only when its "
               "control passes a validity criterion.")
    st.dataframe(tests_table(res).style.format({"p": "{:.3g}"}), hide_index=True, use_container_width=True)
    for why in res["not_performed"]:
        st.caption(f"Not performed: {why}.")
    out_flags = res["replicate_outliers"]
    if out_flags is not None:
        st.caption(f"Replicate check: {out_flags['n_flagged']} replicate(s) of {out_flags['n_checked']} determinations differ from "
                   f"the mean of the others of their determination by more than {out_flags['threshold_sd']:g} standard deviations "
                   f"of all readings ({out_flags['pooled_replicate_sd']:.3g}); they are kept in every test, shown with a red cross.")
    with st.expander("The values, determination by determination"):
        s = res["series"]
        t = pd.DataFrame({"date": s["date"], "line of the file": s["line"], "mean": s["mean"], **s["replicates"]})
        st.dataframe(t, hide_index=True, use_container_width=True)
        st.download_button("Download (CSV)", t.to_csv(index=False).encode(), "negative_control.csv", "text/csv",
                           key="negative_control_download")
