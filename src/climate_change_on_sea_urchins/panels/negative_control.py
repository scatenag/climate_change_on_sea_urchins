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


def _p(p: float | None) -> str:
    """A p in a sentence after 'p': '= 0.0123', '< 0.001' (theme.fmt_p), or '= not computable'."""
    return "= not computable" if p is None else theme.fmt_p(p)


def summary(res: dict) -> str:
    """The sentence of the panel, from the values. "No change detected" only when every test performed could be computed and
    has p at or above the level, and then with the smallest correlation the trend test could see. A p that could not be
    computed (null in the file) is said, and never counted as below the level."""
    alpha, unit, label = res["alpha"], res["control_unit"], res["control_label"]
    t = res["trend"]
    parts = [f"{res['n_with_control']} of {res['n_determinations']} determinations have the {label}."]
    if res.get("constant"):
        parts.append(f"It has the same value, {res['series']['mean'][0]:.3g}{_u(unit)}, in every one of them.")
    rho = "not computable" if t["spearman_rho"] is None else f"{t['spearman_rho']:+.2f}"
    parts.append(f"Trend along the {t['against']}: ρ = {rho} (p {_p(t['spearman_p'])}).")
    ps = [("the trend", t["spearman_p"])]
    c = res["contrast"]
    if c is not None:
        parts.append(f"Before / after {c['split_date']}: mean {c['mean_pre']:.3g}{_u(unit)} → {c['mean_post']:.3g}{_u(unit)} "
                     f"(Mann-Whitney p {_p(c['mannwhitney_p'])}; spread, Levene p {_p(c['levene_p']['median'])}); "
                     f"{c['basis_text']}.")
        ps += [("the level before / after", c["mannwhitney_p"]), ("the spread before / after", c["levene_p"]["median"])]
    for cp in res["changepoints"]:
        ps.append((f"the change point (trim {cp['trim']:g})", cp["p_value"]))
        if cp["significant"]:
            parts.append(f"Change point (trim {cp['trim']:g}): from {cp['break_date']}, mean {cp['mean_pre']:.3g} → "
                         f"{cp['mean_post']:.3g}{_u(unit)} (p {theme.fmt_p(cp['p_value'])}).")
        else:
            parts.append(f"Change point (trim {cp['trim']:g}): none significant (p {_p(cp['p_value'])}).")
    computed = [p for _, p in ps if p is not None]
    missing = [name for name, p in ps if p is None]
    if any(p < alpha for p in computed):
        parts.append(f"At least one test has p < {alpha:g}: the control moved, and part of a change of the response could come "
                     "from the method rather than from the organisms.")
    elif missing:
        parts.append(f"No test that could be computed has p < {alpha:g}, but {', '.join(missing)} could not be computed: the "
                     "values do not vary enough, and no conclusion on the stability of the control is drawn.")
    else:
        r = t["min_detectable_r"]
        parts.append(f"No change detected at {alpha:g}. With {t['n']} determinations the trend test sees a correlation of about "
                     f"|ρ| ≥ {r:.2f} four times in five: a smaller drift can pass unnoticed, so this is no proof of stability.")
    return " ".join(parts)


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: its sentence; a check of the method, nothing counted."""
    return {"headline": summary(json.loads((out / "negative_control.json").read_text())), "passing": None,
            "note": "not counted: a check of the method (the negative controls), not of the response"}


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
    """One row per test; a p that could not be computed stays empty (shown as "not computable"), and the place of a change
    point that is not significant is not given."""
    rho = res["trend"]["spearman_rho"]
    rows = [{"test": "trend (Spearman)", "p": res["trend"]["spearman_p"], "value": "ρ not computable" if rho is None else f"ρ = {rho:+.3f}"}]
    c = res["contrast"]
    if c is not None:
        lev = c["levene_p"]
        rows += [{"test": f"before/after {c['split_date']}: level (Mann-Whitney)", "p": c["mannwhitney_p"],
                  "value": f"{c['mean_pre']:.3g} → {c['mean_post']:.3g} (n {c['n_pre']} / {c['n_post']})"},
                 {"test": f"before/after {c['split_date']}: spread (Levene, median)", "p": lev["median"],
                  "value": f"mean-centred p {_p(lev['mean'])}, trimmed p {_p(lev['trimmed'])}"}]
    for cp in res["changepoints"]:
        where = f"from {cp['break_date']}, " if cp["significant"] else "no significant split, "
        rows.append({"test": f"change point, QLR (trim {cp['trim']:g})", "p": cp["p_value"],
                     "value": f"{where}φ = {cp['phi']:.2f}, B = {cp['B']}"})
    return pd.DataFrame(rows)


NOT_COMPUTABLE = "not computable"   # what the p cell of a test without a p value shows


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
    tests = tests_table(res)
    st.dataframe(theme.styled(tests, p_missing=NOT_COMPUTABLE), hide_index=True, use_container_width=True, placeholder=NOT_COMPUTABLE,
                 column_config=theme.column_help(tests, {"p": "p value"}))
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
        theme.dataframe(t)
        st.download_button("Download (CSV)", t.to_csv(index=False).encode(), "negative_control.csv", "text/csv",
                           key="negative_control_download")
