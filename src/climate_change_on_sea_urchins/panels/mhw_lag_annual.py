"""Panel of the annual analysis of the engine: the annual heatwave metrics against the annual response, by lag in years
(`mhw_lag_annual.csv`, `mhw_lag_annual_summary.json`). Mirrors section 4 of the regime-shift tab of the dashboard of the case
(the four numbers, the verdict, the grid of detrended correlations and the scatter of the strongest pair), drawn from the files."""
from __future__ import annotations

import calendar
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ..study_frames import year_label
from . import theme

SECTION = "Heatwaves and response"
PREDICTORS = {"event_count": "number of heatwaves", "total_mhw_days": "heatwave days",
              "cum_intensity_sum": "cumulative intensity (°C·days above the threshold)",
              "max_intensity": "strongest peak (°C above the threshold)"}


def _parameters(out: Path) -> dict:
    return json.loads((out / "run.json").read_text())["parameters"]


def _unit(unit: str | None) -> str:
    return "" if unit in ("1", "", None) else f" ({unit})"


def _years(n: int) -> str:
    return "the same year" if n == 0 else f"{n} year{'s' if n != 1 else ''} before"


def what(predictor: str, lag: int) -> str:
    return f"{PREDICTORS.get(predictor, predictor)}, {_years(lag)}"


def survives(summary: dict) -> bool | None:
    """Whether the strongest pair in the adverse direction survives the Benjamini-Hochberg correction over all the pairs; None
    when there is no such pair. The sentence, the metric and the card read it here."""
    best = summary["best_signal"]
    return None if best is None else bool(best["p_detrended_fdr_bh"] < summary["alpha"])


def sentence(summary: dict) -> str:
    """The verdict in words, from the values: how many pairs were tested, the strongest one in the adverse direction (or that
    there is none), whether it survives the correction, and how much a few pairs can show."""
    years, start = summary["years_used"], summary.get("year_start_month", 1)
    span = (f"{years[0]}–{years[-1]}" if start == 1 else f"{year_label(years[0], start)} to {year_label(years[-1], start)}")
    head = (f"{len(years)} complete years ({span}), {summary['tests']} pairs of a heatwave metric and a lag "
            f"tested on the series without their linear trend.")
    best = summary["best_signal"]
    if summary["tests"] == 0:
        return (f"{len(years)} complete years ({span}): no pair of a heatwave metric and a lag has at least "
                f"{summary['min_pairs']} years with a value, so nothing was tested.")
    if best is None:
        return head + " No pair goes in the adverse direction (more heatwave exposure, a worse response): nothing to pick."
    alpha = summary["alpha"]
    mdr = best["min_detectable_r"]
    power = (f" With {best['n']} years, only a correlation of about {mdr:.2f} or stronger would be seen four times out of five."
             if mdr is not None else "")
    rho = best["rho_detrended_spearman"]
    base = (f"{head} The strongest in the adverse direction: {what(best['predictor'], best['lag_years'])} "
            f"(ρ = {rho:+.2f}, p {theme.fmt_p(best['p_detrended_spearman'])}, {best['n']} years).")
    if survives(summary):
        verdict = (f" It survives the Benjamini-Hochberg correction over the {summary['tests']} tests (p "
                   f"{theme.fmt_p(best['p_detrended_fdr_bh'])}). It was chosen among many on these same data: the checks below are not "
                   "an independent confirmation.")
    elif best["p_detrended_spearman"] < alpha:
        verdict = (f" It does not survive the correction over the {summary['tests']} tests (p {theme.fmt_p(best['p_detrended_fdr_bh'])}): "
                   "exploratory, a hypothesis to test on other data, not a finding.")
    else:
        verdict = " Not even this one is below the threshold before the correction: no signal beyond the trend."
    return base + verdict + power


def glance(out: Path) -> dict:
    """What the results at a glance say of this exploratory analysis: its sentence, and only what the sentence speaks of, the
    strongest pair in the adverse direction and whether it survives the correction (`survives`)."""
    summary = json.loads((out / "mhw_lag_annual_summary.json").read_text())
    ok = survives(summary)
    if ok is None:
        return {"headline": sentence(summary), "passing": None, "exploratory": True,
                "note": "no pair in the adverse direction" if summary["tests"] else "nothing tested"}
    return {"headline": sentence(summary), "passing": int(ok), "of": 1, "exploratory": True, "corrected": True,
            "label": f"strongest pair in the adverse direction (picked among {summary['tests']})"}


def grid_figure(grid: pd.DataFrame, alpha: float) -> go.Figure:
    preds = [p for p in PREDICTORS if p in set(grid["predictor"])]
    lags = sorted(grid["lag_years"].unique())
    rho = grid.pivot(index="predictor", columns="lag_years", values="rho_detrended").reindex(index=preds, columns=lags)
    p = grid.pivot(index="predictor", columns="lag_years", values="p_detrended_fdr").reindex(index=preds, columns=lags)
    raw = grid.pivot(index="predictor", columns="lag_years", values="p_detrended").reindex(index=preds, columns=lags)
    text = [[("" if np.isnan(r) else f"{r:+.2f}{' ★' if q < alpha else (' ·' if pr < alpha else '')}")
             for r, q, pr in zip(rr, qq, pp)] for rr, qq, pp in zip(rho.values, p.values, raw.values)]
    fig = go.Figure(go.Heatmap(z=rho.values, x=[_years(int(l)) for l in lags], y=[PREDICTORS[x] for x in preds], zmin=-1, zmax=1,
                               colorscale="RdBu_r", text=text, texttemplate="%{text}", colorbar=dict(title="ρ"),
                               hovertemplate="%{y}<br>%{x}<br>ρ %{z:.2f}<extra></extra>"))
    fig.update_xaxes(title_text="heatwave metric of …", side="bottom")
    return fig


def scatter_figure(pairs: pd.DataFrame, best: dict, label: str, unit: str, start_month: int = 1) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Year by year", "Without the trend of either series"),
                        specs=[[{"secondary_y": True}, {}]])
    fig.add_trace(go.Scatter(x=pairs["year"], y=pairs["response"], mode="lines+markers", name=f"annual {label}",
                             line=dict(color=theme.RESPONSE, width=2)), row=1, col=1)
    fig.add_trace(go.Bar(x=pairs["year"], y=pairs["predictor"], name=what(best["predictor"], best["lag_years"]),
                         marker_color=theme.HEAT, opacity=0.45), row=1, col=1, secondary_y=True)
    x, y = pairs["predictor_residual"].to_numpy(float), pairs["response_residual"].to_numpy(float)
    names = [year_label(int(v), start_month) for v in pairs["year"]]
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers+text", text=names, textposition="top center",
                             textfont=dict(size=9, color="#6c757d"), marker=dict(color=theme.HEAT, size=10, line=dict(color="white", width=1)),
                             showlegend=False), row=1, col=2)
    if len(x) > 1 and np.ptp(x) > 0:
        slope, icpt = np.polyfit(x, y, 1)
        xs = np.array([x.min(), x.max()])
        fig.add_trace(go.Scatter(x=xs, y=slope * xs + icpt, mode="lines", line=dict(color=theme.HEAT_DARK, width=2), showlegend=False),
                      row=1, col=2)
    fig.update_yaxes(title_text=f"{label}{_unit(unit)}", row=1, col=1, secondary_y=False)
    fig.update_yaxes(showgrid=False, row=1, col=1, secondary_y=True)
    fig.update_xaxes(title_text=f"{PREDICTORS.get(best['predictor'], best['predictor'])}, residual", row=1, col=2)
    fig.update_yaxes(title_text=f"{label}, residual", row=1, col=2)
    fig.update_layout(hovermode="closest")
    if start_month != 1:
        fig.update_xaxes(tickvals=list(pairs["year"]), ticktext=names, row=1, col=1)
    return fig


def render(out: Path, state: dict) -> None:
    p = _parameters(out)
    label, unit = p["response_label"], p["response_unit"]
    grid = pd.read_csv(out / "mhw_lag_annual.csv")
    summary = json.loads((out / "mhw_lag_annual_summary.json").read_text())
    alpha, best, rob = summary["alpha"], summary["best_signal"], summary["robustness"]
    start = summary.get("year_start_month", 1)            # a run before ADR-0026: calendar years
    year = (f" A year runs from {calendar.month_name[start]} to {calendar.month_name[start - 1]} and is named by the year it starts "
            f"in ({year_label(2004, start)} is {calendar.month_name[start]} 2004 to {calendar.month_name[start - 1]} 2005)."
            if start != 1 else "")
    st.markdown("##### Do heatwave years leave a mark on the response of the following years?")
    st.write("Each complete year gets one value of the response (the mean of its measured months) and four heatwave numbers. "
             "Each number is compared with the response of the same year and of up to "
             f"{summary['max_lag_years']} years later, after removing the long-term trend of both (a shared trend alone would "
             "make any two series look related)." + year + " " + sentence(summary))
    if best is not None:
        a, b, c, d = st.columns(4)
        a.metric("Strongest pair", PREDICTORS.get(best["predictor"], best["predictor"]).split(" (")[0], _years(best["lag_years"]),
                 delta_color="off")
        b.metric("Correlation without trend", f"{best['rho_detrended_spearman']:+.2f}",
                 help=f"Spearman ρ, p {theme.fmt_p(best['p_detrended_spearman'])}")
        c.metric("Leave-one-year-out", f"{rob['jackknife_frac_below_alpha']:.0%}",
                 help=f"share of the refits without one year still below p = {alpha:g}")
        d.metric("Survives the correction?", "yes" if survives(summary) else "no",
                 help=f"Benjamini-Hochberg over {summary['tests']} tests: p {theme.fmt_p(best['p_detrended_fdr_bh'])}")
        if summary["verdict"] == "exploratory_suggestive":
            st.warning("Exploratory: the strongest of many pairs, picked on the same data. A hypothesis to test, not a result.")
    if grid.empty:
        return
    theme.show(grid_figure(grid, alpha), height=320, title="Correlation without trend, every metric and lag", key="mhw_lag_annual_grid")
    st.caption(f"Red: more heatwave goes with a higher response; blue: with a lower one. ★ below p = {alpha:g} after the "
               f"Benjamini-Hochberg correction over all {summary['tests']} cells; · below {alpha:g} before it only. A year without "
               "heatwaves counts as 0 events and 0 days; it has no peak, so the strongest-peak row uses fewer years.")
    if best is not None:
        pairs = pd.DataFrame(summary["pairs"])
        theme.show(scatter_figure(pairs, best, label, unit, start), height=360, key="mhw_lag_annual_pairs")
        st.caption(f"The strongest pair in the adverse direction. Left: the annual response and the heatwave metric it is paired "
                   f"with ({_years(best['lag_years'])}). Right: the same years without the linear trend of each series, the line "
                   f"is the least-squares fit. Checks on this pair (not independent: it was chosen on these data): Pearson r = "
                   f"{rob['pearson_r']:+.2f} (p {theme.fmt_p(rob['pearson_p'])}); the response leading the heatwaves instead, "
                   f"ρ = {rob['reverse_direction_rho']:+.2f} (p {theme.fmt_p(rob['reverse_direction_p'])}).")
    left = summary["years_left_out"]
    if left:
        st.caption("Years left out: " + "; ".join(f"{year_label(y['year'], start)} ({y['reason']})" for y in left) + ".")
    with st.expander("All pairs tested"):
        t = grid.assign(metric=grid["predictor"].map(PREDICTORS))
        theme.dataframe(t)
        st.download_button("Download CSV", grid.to_csv(index=False), "mhw_lag_annual.csv", "text/csv", key="mhw_lag_annual_csv")
