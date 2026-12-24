"""Panel of the regime shift: Pettitt breaks of the response, of the annual heatwave series and of each variable, the
environmental index (PC1) and the early-warning signals (`regime_shift_summary.json`, `regime_shift_changepoints.csv`,
`regime_shift_stress_index.csv`). The charts of the "Regime shift" tab of the dashboard of the case, section 3."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from . import theme

SECTION = "Regime shift"
INDEX = "#6a4c93"


def significant_metrics(summary: dict) -> list[tuple[str, str]]:
    """The numbers shown big: only breaks that are significant, a distance only when both are, and the share of the index
    (not a test). A break that is not significant is never a metric."""
    alpha, out = summary["alpha"], []
    r, h = summary["response_regime_shift"], summary["mhw_exposure_break"]
    if r is not None and r["p_value"] < alpha:
        out.append((f"Break in {summary['response_label']}", r["break"][:7]))
    if h is not None and h["p_value"] < alpha:
        out.append(("Break in heatwave days", str(h["break"])))
    if summary["exposure_precedes_response_years"] is not None:
        out.append(("Years between the breaks", f"{summary['exposure_precedes_response_years']:+d}"))
    if summary["multifactorial_stress_index"] is not None:
        out.append(("Environment in one index (PC1)", f"{summary['multifactorial_stress_index']['pc1_variance_explained'] * 100:.0f}%"))
    return out


def breaks_sentence(table: pd.DataFrame, alpha: float) -> str:
    """How many series show a break, from the table."""
    if table.empty:
        return "No series could be tested for a break."
    sig = table[table["p_value"] < alpha]
    if sig.empty:
        return f"None of the {len(table)} series tested shows a break with p < {alpha:g}."
    names = ", ".join(f"{series} (after {str(brk)[:7]})" for series, brk in zip(sig["series"], sig["break"]))
    return (f"{len(sig)} of the {len(table)} series tested show a break with p < {alpha:g}: {names}. "
            f"After the Benjamini-Hochberg correction over all of them, {int((table['p_bh'] < alpha).sum())} remain.")


def exposure_figure(summary: dict) -> go.Figure | None:
    """Heatwave days per year (bars) and the yearly mean of the response (line), with the significant breaks."""
    heat = summary["annual_heatwaves"].get("heatwave days per year")
    resp = pd.DataFrame(summary["response_monthly"])
    if heat is None and resp.empty:
        return None
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if heat is not None:
        fig.add_trace(go.Bar(x=heat["years"], y=heat["values"], name="heatwave days per year", marker_color=theme.HEAT, opacity=0.45),
                      secondary_y=False)
    if not resp.empty:
        yearly = resp.assign(year=pd.to_datetime(resp["dates"]).dt.year).groupby("year")["values"].mean()
        fig.add_trace(go.Scatter(x=yearly.index, y=yearly.values, mode="lines+markers", name=f"{summary['response_label']} (yearly mean)",
                                 line=dict(color=theme.RESPONSE, width=2)), secondary_y=True)
    alpha = summary["alpha"]
    h, r = summary["mhw_exposure_break"], summary["response_regime_shift"]
    if h is not None and h["p_value"] < alpha:
        fig.add_shape(type="line", xref="x", yref="paper", x0=int(h["break"]) + 0.5, x1=int(h["break"]) + 0.5, y0=0, y1=1,
                      line=dict(color=theme.HEAT_DARK, width=2, dash="dash"))
    if r is not None and r["p_value"] < alpha:
        x = int(r["break"][:4]) + (int(r["break"][5:7]) - 0.5) / 12 - 0.5
        fig.add_shape(type="line", xref="x", yref="paper", x0=x, x1=x, y0=0, y1=1, line=dict(color=theme.DEEP, width=2, dash="dash"))
    fig.update_yaxes(title_text="heatwave days", secondary_y=False)
    fig.update_yaxes(title_text=summary["response_label"], secondary_y=True, showgrid=False)
    return fig


def index_figure(stress: pd.DataFrame) -> go.Figure:
    yearly = stress.assign(year=stress["Datetime"].dt.year).groupby("year")["stress_pc1"].mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=stress["Datetime"], y=stress["stress_pc1"], mode="lines", name="monthly",
                             line=dict(color=INDEX, width=1), opacity=0.45))
    fig.add_trace(go.Scatter(x=pd.to_datetime(yearly.index.astype(str) + "-07-01"), y=yearly.values, mode="lines+markers",
                             name="yearly mean", line=dict(color=INDEX, width=2.5), fill="tozeroy", fillcolor="rgba(106, 76, 147, 0.12)"))
    fig.add_hline(y=0, line=dict(color=theme.NEUTRAL, width=1))
    fig.update_yaxes(title_text="index (PC1, no unit)")
    return fig


def loadings_figure(loadings: dict) -> go.Figure:
    names = list(loadings)
    return go.Figure(go.Bar(x=[loadings[n] for n in names], y=names, orientation="h",
                            marker_color=[theme.color_of(n) for n in names])).update_xaxes(title_text="weight in the index")


def environment_figure(annual: dict, table: pd.DataFrame, alpha: float) -> go.Figure:
    names = list(annual)
    fig = make_subplots(rows=len(names), cols=1, shared_xaxes=True, vertical_spacing=0.06, subplot_titles=names)
    for i, name in enumerate(names, start=1):
        a = annual[name]
        fig.add_trace(go.Scatter(x=a["years"], y=a["values"], mode="lines+markers", name=name, showlegend=False,
                                 line=dict(color=theme.color_of(name), width=1.8)), row=i, col=1)
        row = table[(table["kind"] == "environment") & (table["series"] == name)]
        if not row.empty and row["p_value"].iloc[0] < alpha:
            x = int(row["break"].iloc[0]) + 0.5
            fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, xref=f"x{i if i > 1 else ''}", yref=f"y{i if i > 1 else ''} domain",
                          line=dict(color=theme.BAD, width=2, dash="dash"))
    return fig


def ews_figure(ews: dict) -> go.Figure:
    dates = pd.to_datetime(ews["dates"])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=(f"variance (Kendall τ = {ews['variance_kendall_tau']:+.2f}, p = {ews['variance_p']:.2g})",
                                        f"lag-1 autocorrelation (Kendall τ = {ews['ar1_kendall_tau']:+.2f}, p = {ews['ar1_p']:.2g})"))
    fig.add_trace(go.Scatter(x=dates, y=ews["variance"], mode="lines", line=dict(color=theme.OCEAN, width=2), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=ews["ar1"], mode="lines", line=dict(color=theme.DEEP, width=2), showlegend=False), row=2, col=1)
    return fig


def render(out: Path, state: dict) -> None:
    summary = json.loads((out / "regime_shift_summary.json").read_text())
    table = pd.read_csv(out / "regime_shift_changepoints.csv", dtype={"break": str, "first_after": str})
    stress = pd.read_csv(out / "regime_shift_stress_index.csv", parse_dates=["Datetime"])
    alpha, label = summary["alpha"], summary["response_label"]
    st.markdown(f"*What this shows:* whether the {label} and its environment changed state, and when; an index that sums up "
                "how the environment moved; and whether the response showed the signs that often come before a tipping point.")
    metrics = significant_metrics(summary)
    if metrics:
        for c, (name, value) in zip(st.columns(len(metrics)), metrics):
            c.metric(name, value)
    st.markdown(summary["verdict"])

    fig = exposure_figure(summary)
    if fig is not None:
        theme.show(fig, height=340, title="Heatwave exposure and the response, year by year", key="regime_shift_exposure")
        st.caption("How to read it: bars, heatwave days per complete year (a year without a heatwave is 0); line, the yearly "
                   f"mean of the months with a measurement of the {label}. Dashed lines mark only the breaks that are significant "
                   "(heatwaves in dark red, response in blue). Two breaks close in time do not show that one caused the other; and "
                   "with a fixed climatology a warming sea produces more heatwave days, so a break here can be a trend read as a step.")

    if summary["multifactorial_stress_index"] is not None:
        ix = summary["multifactorial_stress_index"]
        st.markdown("**The environment in one index**")
        c1, c2 = st.columns([2, 1])
        with c1:
            theme.show(index_figure(stress), height=300, title="Environmental index (PC1)", key="regime_shift_index")
        with c2:
            theme.show(loadings_figure(ix["pc1_loadings"]), height=300, title="What it is made of", key="regime_shift_loadings")
        st.caption(f"How to read it: the index is the first principal component of the monthly anomalies (each month minus the "
                   f"mean of its calendar month) of {', '.join(ix['variables'])}, {ix['first'][:7]} to {ix['last'][:7]} "
                   f"({ix['n_months']} months); it carries {ix['pc1_variance_explained'] * 100:.0f}% of their variance. Its sign "
                   "is set so that it rises with time; a bar to the right means the variable moves with the index. No variable is "
                   "assumed to be a stress: what is good or bad for the organism is not decided here.")

    if summary["annual_environment"]:
        st.markdown("**Breaks of each variable**")
        st.write(breaks_sentence(table, alpha))
        n = len(summary["annual_environment"])
        theme.show(environment_figure(summary["annual_environment"], table, alpha), height=120 + 140 * n,
                   title="Yearly means (years with all 12 months)", key="regime_shift_environment")
        st.caption("How to read it: a dashed red line marks a Pettitt break with p below the significance level, placed after "
                   "the last year before the change. The Pettitt test treats the years as independent, which they are not: its p "
                   "values describe, they do not prove.")

    ews = summary["early_warning_signals"]
    if ews is not None:
        st.markdown("**Early-warning signals**")
        theme.show(ews_figure(ews), height=380, title=f"{label}: indicators in a moving window of {ews['window']} months",
                   key="regime_shift_ews")
        st.caption(f"How to read it: before a tipping point a system often recovers more slowly from small shocks, so its "
                   f"variance and its month-to-month memory rise. Both are computed in a window of half the series "
                   f"({ews['first'][:7]} to {ews['last'][:7]}, {ews['n']} consecutive months with a measurement) after removing "
                   f"the slow trend; each p is the share of {ews['surrogates']} random series with the same memory that rise as much. "
                   "Not detecting them does not exclude a change of state; detecting them does not prove one is coming.")

    with st.expander("All the break tests"):
        shown = table.rename(columns={"break": "last value before the change", "first_after": "first value after"})
        st.dataframe(shown.style.format({"p_value": "{:.3g}", "p_bh": "{:.3g}", "mean_before": "{:.3g}", "mean_after": "{:.3g}"}, na_rep="—"),
                     hide_index=True, use_container_width=True)
        st.download_button("Download (CSV)", table.to_csv(index=False).encode(), "regime_shift_changepoints.csv", "text/csv",
                           key="regime_shift_download")
