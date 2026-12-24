"""Panel of the correlations between trend components of the engine: `corr_pairs.csv`, `correlations_summary.json`."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import theme

SECTION = "Correlations"
KEY = "correlations"


def read(out: Path):
    return pd.read_csv(out / "corr_pairs.csv"), json.loads((out / "correlations_summary.json").read_text())


def matrices(pairs: pd.DataFrame, period: str, order: list[str]):
    """The symmetric matrices (r, p, n, effective n) of one period, rows and columns in `order` (series with no pair left out)."""
    part = pairs[pairs["period"] == period]
    names = [s for s in order if s in set(part["a"]) | set(part["b"])]
    out = {k: pd.DataFrame(np.nan, index=names, columns=names) for k in ("spearman_r", "p_value", "n", "n_eff")}
    for r in part.itertuples():
        for k in out:
            out[k].loc[r.a, r.b] = out[k].loc[r.b, r.a] = getattr(r, k)
    for s in names:
        out["spearman_r"].loc[s, s] = 1.0
    return out


def cell_text(r: float, p: float, alpha: float) -> str:
    """What a cell shows: r, with 'ns' when its p (effective pairs) is not below alpha or could not be computed."""
    if r != r:
        return "—"
    return f"{r:.2f}" if (p == p and p < alpha) else f"{r:.2f} ns"


def summary_sentence(pairs: pd.DataFrame, period: str, alpha: float) -> str:
    part = pairs[(pairs["period"] == period) & pairs["spearman_r"].notna()]
    if part.empty:
        return "No pair of series has enough months in common in this period."
    with_p = part[part["p_value"].notna()]
    low = int((with_p["p_value"] < alpha).sum())
    strongest = part.loc[part["spearman_r"].abs().idxmax()]
    text = (f"{len(part)} pairs; effective number of pairs from {part['n_eff'].min():.1f} to {part['n_eff'].max():.1f} "
            f"(of {int(part['n'].min())} to {int(part['n'].max())} months in common). {low} of {len(with_p)} pairs with a p value "
            f"have p below {alpha:g}")
    if len(with_p) < len(part):
        text += f"; {len(part) - len(with_p)} have too few effective pairs for a p value"
    return text + f". Strongest: {strongest['a']} and {strongest['b']}, r = {strongest['spearman_r']:+.2f}."


def heatmap(m: dict, names: dict, alpha: float) -> go.Figure:
    r = m["spearman_r"]
    labels = [names[s] for s in r.index]
    text = [[cell_text(r.iloc[i, j], m["p_value"].iloc[i, j] if i != j else 0.0, alpha) if i != j else "1"
             for j in range(len(r))] for i in range(len(r))]
    custom = np.dstack([m["n"].to_numpy(), m["n_eff"].to_numpy(), m["p_value"].to_numpy()])
    fig = go.Figure(go.Heatmap(z=r.to_numpy(), x=labels, y=labels, zmin=-1, zmax=1, colorscale="RdBu_r", text=text,
                               texttemplate="%{text}", customdata=custom, colorbar=dict(title="r"),
                               hovertemplate="%{y} × %{x}<br>r = %{z:.2f}<br>months in common %{customdata[0]}<br>"
                                             "effective pairs %{customdata[1]:.1f}<br>p %{customdata[2]:.3g}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(hovermode="closest")
    return fig


def render(out: Path, state: dict) -> None:
    pairs, summary = read(out)
    label, alpha = summary["response_label"], summary["alpha"]
    order = list(summary["periods"]["all"]["series"])
    names = {s: theme.series_name(s, label) for s in order}
    shown = pairs.assign(a=pairs["a"].map(names), b=pairs["b"].map(names))
    st.write("Do two series rise and fall together over the years? Each cell is Spearman's correlation between the slow "
             "parts (the trend components) of two series; the heatwave metrics enter as monthly values.")
    periods = list(summary["periods"])
    period_names = {p: ("whole record" if p == "all" else f"{p} {summary['split_date']}")
                    + (f" ({summary['periods'][p]['first']}–{summary['periods'][p]['last']})" if summary["periods"][p]["first"] else
                       " (no month)") for p in periods}
    period = st.radio("Period", periods, format_func=period_names.get, horizontal=True, key=f"{KEY}_period") if len(periods) > 1 else "all"
    m = matrices(pairs, period, order)
    if len(m["spearman_r"]) >= 2:
        theme.show(heatmap(m, names, alpha), height=max(380, 70 * len(m["spearman_r"]) + 120), key=f"{KEY}_heatmap")
    st.write(summary_sentence(shown, period, alpha))
    left = [f"{names[s]} ({v['reason']})" for s, v in summary["periods"][period]["series"].items() if not v["included"]]
    if left:
        st.caption("Left out in this period: " + "; ".join(left) + ".")
    st.caption(f"How to read it: red, the two rise and fall together; blue, one rises when the other falls. 'ns': the p value, "
               f"computed on the effective number of pairs (Pyper & Peterman 1998: smooth trends carry far fewer independent "
               f"values than months), is not below {alpha:g} or could not be computed. Two series that both grow or both fall are "
               "correlated even without any link between them: these correlations describe co-movement, they do not show a cause, "
               "and no correction for the many pairs is applied."
               + (f" The response was smoothed with a {summary['response_presmoothing_months']}-month moving average before its "
                  "decomposition, as the study declares." if summary["response_presmoothing_months"] else ""))
    with st.expander("Table and download"):
        table = shown[shown["period"] == period].drop(columns=["period"]).rename(columns={
            "a": "series A", "b": "series B", "n": "months in common", "spearman_r": "Spearman r", "n_eff": "effective pairs",
            "p_value": "p (effective pairs)", "r_min_detectable": "smallest |r| detectable", "reason": "note"})
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.download_button("Correlations (CSV)", shown.to_csv(index=False).encode(), "trend_correlations.csv", "text/csv",
                           key=f"{KEY}_dl")
