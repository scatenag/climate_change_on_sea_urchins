"""Panel of the heatwave -> variables lag analysis of the engine (mhw_analysis.run_in_study): the lag profile of one variable
(month-to-month changes and levels), the lag map of every variable, Granger causality, and the ARDL cumulative effect. It
mirrors the lag tab of the dashboard of the case without its exploratory sub-analyses (ADR-0025)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import theme

SECTION = "Heatwaves and response"
KEY = "mhw_analysis"
STAR = "★"
ECHO = "≈"                     # a lag that passes and is marked as a probable echo of a stronger one (mhw_analysis.echo_marks)
RESPONSE = "response"          # the id of the response in the files of the engine
ECHO_LIMIT = ("A first difference spreads one real lag onto its neighbours with the opposite sign ({acf1}). A lag that passes "
              "the correction but adds nothing once a stronger lag is known is marked as a probable echo. The mark is a reading "
              "aid, not a test, and changes no count.")


def read(out: Path) -> dict:
    d = {"levels": pd.read_csv(out / "ccf_results.csv"), "diff": pd.read_csv(out / "ccf_results_diff.csv"),
         "granger": json.loads((out / "granger_results.json").read_text()),
         "summary": json.loads((out / "mhw_analysis_summary.json").read_text()),
         "params": json.loads((out / "run.json").read_text())["parameters"],
         "ardl": pd.read_csv(out / "ardl_response.csv") if (out / "ardl_response.csv").is_file() else None,
         "context": pd.read_csv(out / "ccf.csv") if (out / "ccf.csv").is_file() else None}
    return d


def _worse(direction: str, r: float) -> str:
    """Whether a positive association with heatwaves moves the response toward its adverse side."""
    toward = (r < 0) if direction == "decrease" else (r > 0)
    return "worse" if toward else "better"


def _months(k: int) -> str:
    return f"{k} month{'s' if k != 1 else ''}"


def _echo(rows: pd.DataFrame) -> pd.Series:
    """The lags marked as a probable echo of a stronger lag of the same variable (none in a table without the column)."""
    return rows["echo_of"].notna() if "echo_of" in rows.columns else pd.Series(False, index=rows.index)


def _and(items) -> str:
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def echo_limit(acf1: float | None) -> str:
    """The limit of the echo mark, with the lag-1 autocorrelation of the heatwave measure's month-to-month changes in words."""
    if acf1 is None:
        words = "month-to-month changes of a driver are often negatively autocorrelated"
    elif acf1 < 0:
        words = f"month-to-month changes of the driver are negatively autocorrelated here: {acf1:+.2f}"
    else:
        words = f"here the lag-1 autocorrelation of the month-to-month changes of the driver is {acf1:+.2f}, not negative"
    return ECHO_LIMIT.format(acf1=words)


def headline(diff: pd.DataFrame, label: str, direction: str, alpha: float) -> str:
    """How many lagged correlations on month-to-month changes pass the correction within their variable and over all the
    tests together, and the strongest one."""
    tested = diff[diff["p_value"].notna()]
    sig = tested[tested["p_bh"] < alpha]
    n_all = int((tested["p_bh_all"] < alpha).sum())
    if sig.empty:
        return (f"No lag passes the Benjamini-Hochberg correction (α = {alpha:g}) in any of the {len(tested)} lagged "
                "correlations on month-to-month changes, neither within each variable nor over all of them together.")
    text = (f"{len(sig)} of {len(tested)} lagged correlations on month-to-month changes pass the Benjamini-Hochberg "
            f"correction within their variable (α = {alpha:g}); {n_all} pass it over all {len(tested)} tests together.")
    best = sig.loc[sig["p_bh"].idxmin()]
    name = theme.series_name(best["variable"], label)
    text += (f" The strongest: {name} at a lag of {_months(int(best['lag']))} (r = {best['spearman_r']:+.2f}, corrected p "
             f"{theme.fmt_p(best['p_bh'])})")
    if best["variable"] == RESPONSE:
        text += f": a stronger heatwave goes with a {_worse(direction, best['spearman_r'])} {label} that many months later"
    if not best["p_bh_all"] < alpha:
        text += "; it does not pass the correction over all the tests together"
    text += "."
    echoes = sig[_echo(sig)]
    if not echoes.empty:
        where = "; ".join(f"{theme.series_name(v, label)}: lag{'s' if len(g) > 1 else ''} {_and(int(x) for x in g['lag'])}"
                          for v, g in echoes.groupby("variable", sort=False))
        text += (f" Of these, {len(echoes)} {'are probable echoes' if len(echoes) > 1 else 'is a probable echo'} of a stronger "
                 f"lag of their variable ({where}).")
    return text


def variable_sentence(rows: pd.DataFrame, variable: str, label: str, direction: str, alpha: float) -> str:
    """The lag profile of one variable in a sentence: the lags that pass, or what the pairs could have detected."""
    name = theme.series_name(variable, label)
    tested = rows[rows["p_value"].notna()]
    if tested.empty:
        return f"{name}: no lag has enough pairs to be tested."
    sig = tested[tested["p_bh"] < alpha]
    if sig.empty:
        n = int(tested["n"].median())
        r_min = tested["min_detectable_r"].median()
        return (f"{name}: no lag passes the correction. With about {n} pairs per lag, only a correlation of about "
                f"|r| ≥ {r_min:.2f} would be detected 80% of the time: a weaker link cannot be excluded.")
    lags = ", ".join(str(int(x)) for x in sig["lag"])
    best = sig.loc[sig["p_bh"].idxmin()]
    text = (f"{name}: lag{'s' if len(sig) > 1 else ''} {lags} pass{'' if len(sig) > 1 else 'es'} the correction; the "
            f"strongest at {_months(int(best['lag']))} (r = {best['spearman_r']:+.2f}, corrected p {theme.fmt_p(best['p_bh'])})")
    if variable == RESPONSE:
        text += f", where a stronger heatwave goes with a {_worse(direction, best['spearman_r'])} {label}"
    echoes = sig[_echo(sig)]
    for k, g in (echoes.groupby("echo_of", sort=True) if not echoes.empty else ()):
        lags = [int(x) for x in g["lag"]]
        text += (f"; lag{'s' if len(lags) > 1 else ''} {_and(lags)} {'are probable echoes' if len(lags) > 1 else 'is a probable echo'} "
                 f"of lag {int(k)} (partial p ≥ {alpha:g} once it is known)")
    return text + "."


def granger_table(granger: dict, label: str) -> pd.DataFrame:
    rows = [{"variable": theme.series_name(v, label), "lag": int(lag), "p_value": p, "p_bh": g["p_fdr"][lag]}
            for v, g in granger.items() for lag, p in g["p"].items()]
    return pd.DataFrame(rows, columns=["variable", "lag", "p_value", "p_bh"])


def granger_sentence(granger: dict, states: dict, label: str, alpha: float) -> str:
    t = granger_table(granger, label)
    off = [theme.series_name(v, label) for v, s in states.items() if s["status"] != "runs"]
    if t.empty:
        return "Granger causality could not be tested on any variable (the reasons are in the tables below)."
    hits = []
    for v, sub in t.groupby("variable", sort=False):
        s = sub[sub["p_bh"] < alpha]
        if not s.empty:
            best = s.loc[s["p_bh"].idxmin()]
            hits.append(f"{v} (lag {int(best['lag'])}, corrected p {theme.fmt_p(best['p_bh'])})")
    tested = t["variable"].nunique()
    text = (f"Past heatwaves improve the prediction of {len(hits)} of {tested} variables tested after the correction"
            + (": " + "; ".join(hits) + "." if hits else "."))
    if off:
        text += f" Not tested: {', '.join(off)}."
    return text


def ardl_sentence(ardl: pd.DataFrame, label: str, unit: str, direction: str) -> str:
    last = ardl.dropna(subset=["cumul"]).iloc[-1]
    lo, hi = last["cumul_ci_low"], last["cumul_ci_high"]
    text = (f"Summed over lags 0–{int(last['lag'])}, 1 °C more of monthly peak heatwave intensity goes with a change of "
            f"{last['cumul']:+.3g} {unit} in {label} ({int(last['n_obs'])} months)")
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return text + "; the 95% interval is not available (a coefficient of the sum has no standard error)."
    text = text[:-1] + f", 95% interval {lo:+.3g} to {hi:+.3g})"
    if lo <= 0 <= hi:
        return text + "; the interval includes 0: no cumulative effect is shown."
    return text + f"; the interval excludes 0, toward a {_worse(direction, last['cumul'])} {label}."


def profile_figure(diff_rows: pd.DataFrame, level_rows: pd.DataFrame, alpha: float, context: pd.DataFrame | None) -> go.Figure:
    sig = (diff_rows["p_bh"] < alpha).to_numpy()
    echo = _echo(diff_rows).to_numpy() & sig
    echo_of = diff_rows["echo_of"] if "echo_of" in diff_rows.columns else pd.Series(pd.NA, index=diff_rows.index)
    said = np.array([f"<br>probable echo of lag {int(e)}" if pd.notna(e) else "" for e in echo_of], dtype=object)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=diff_rows["lag"], y=diff_rows["spearman_r"], name="month-to-month changes",
                         marker_color=np.where(echo, theme.HEAT_LIGHT, np.where(sig, theme.HEAT, theme.SEA)),
                         text=np.where(echo, ECHO, np.where(sig, STAR, "")), textposition="outside",
                         customdata=np.c_[diff_rows["n"], diff_rows["p_value"], diff_rows["p_bh"], said],
                         hovertemplate="lag %{x}: r = %{y:+.2f}<br>%{customdata[0]} pairs, p = %{customdata[1]:.3g}, "
                                       "corrected p = %{customdata[2]:.3g}%{customdata[3]}<extra></extra>"))
    fig.add_trace(go.Scatter(x=level_rows["lag"], y=level_rows["spearman_r"], name="levels (descriptive)", mode="lines+markers",
                             line=dict(color=theme.DEEP, dash="dot", width=1.5), marker=dict(symbol="diamond", size=7)))
    rmin = diff_rows["min_detectable_r"]
    if rmin.notna().any():
        for sign in (1, -1):
            fig.add_trace(go.Scatter(x=diff_rows["lag"], y=sign * rmin, mode="lines", line=dict(color=theme.NEUTRAL, dash="dash", width=1),
                                     name="smallest detectable |r|", showlegend=sign == 1, hoverinfo="skip"))
    if context is not None:
        fig.add_trace(go.Scatter(x=context["lag"], y=context["spearman_r"], name="SST anomaly change (context)", mode="lines",
                                 line=dict(color=theme.HEAT_DARK, width=1, dash="longdash")))
    fig.add_hline(y=0, line_color="#495057", line_width=0.8)
    fig.update_xaxes(title_text="lag (months after the heatwave month)", dtick=1)
    fig.update_yaxes(title_text="Spearman r")
    return fig


def heatmap_figure(diff: pd.DataFrame, label: str, alpha: float, value: str = "spearman_r", marks: str = "p_bh") -> go.Figure:
    order = list(dict.fromkeys(diff["variable"]))
    z = diff.pivot(index="variable", columns="lag", values=value).reindex(order)
    p = diff.pivot(index="variable", columns="lag", values=marks).reindex(order)
    text = np.where(p.to_numpy() < alpha, STAR, "")
    lim = float(np.nanmax(np.abs(z.to_numpy()))) if np.isfinite(z.to_numpy()).any() else 1.0
    fig = go.Figure(go.Heatmap(z=z.to_numpy(), x=[str(c) for c in z.columns], y=[theme.series_name(v, label) for v in z.index],
                               text=text, texttemplate="%{text}", textfont=dict(size=16, color="black"), colorscale="RdBu_r",
                               zmid=0, zmin=-lim, zmax=lim, colorbar=dict(title="r"), hoverongaps=False,
                               hovertemplate="%{y}, lag %{x}: r = %{z:+.2f}<extra></extra>"))
    fig.update_xaxes(title_text="lag (months)")
    fig.update_layout(hovermode="closest")
    return fig


def granger_figure(t: pd.DataFrame, alpha: float) -> go.Figure:
    order = list(dict.fromkeys(t["variable"]))
    z = -np.log10(t.pivot(index="variable", columns="lag", values="p_value").reindex(order))
    p = t.pivot(index="variable", columns="lag", values="p_bh").reindex(order)
    fig = go.Figure(go.Heatmap(z=z.to_numpy(), x=[str(c) for c in z.columns], y=list(z.index),
                               text=np.where(p.to_numpy() < alpha, STAR, ""), texttemplate="%{text}",
                               textfont=dict(size=16, color="black"), colorscale="YlOrRd", zmin=0,
                               colorbar=dict(title="−log₁₀ p"),
                               hovertemplate="%{y}, lags 1–%{x}: −log₁₀ p = %{z:.2f}<extra></extra>"))
    fig.update_xaxes(title_text="number of past months in the test (lags)")
    fig.update_layout(hovermode="closest")
    return fig


def ardl_figure(ardl: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(ardl["lag"]) + list(ardl["lag"][::-1]),
                             y=list(ardl["cumul_ci_high"]) + list(ardl["cumul_ci_low"][::-1]), fill="toself",
                             fillcolor="rgba(42,157,143,0.18)", line=dict(width=0), name="95% interval", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ardl["lag"], y=ardl["cumul"], mode="lines+markers", name="cumulative effect",
                             line=dict(color=theme.RESPONSE, width=2.5)))
    fig.add_trace(go.Bar(x=ardl["lag"], y=ardl["coef"], name="effect at each lag", marker_color=theme.SEA, opacity=0.6))
    fig.add_hline(y=0, line_color="#495057", line_width=0.8)
    fig.update_xaxes(title_text="lag (months)", dtick=1)
    return fig


def _download(frame: pd.DataFrame, name: str, key: str) -> None:
    st.download_button(f"Download {name}", frame.to_csv(index=False).encode(), name, "text/csv", key=f"{KEY}_{key}")


def render(out: Path, state: dict) -> None:
    d = read(out)
    s, params = d["summary"], d["params"]
    label, unit, direction = params["response_label"], params["response_unit"], params["adverse_direction"]
    alpha, L = s["alpha"], s["max_lag_months"]
    st.write(f"**What this shows.** Do months with stronger marine heatwaves come before changes in {label} or in the "
             f"environment, 0 to {L} months later? The heatwave measure is the {s['driver_label']} "
             f"({s['events']} heatwaves; a value above 0 in {s['driver_nonzero_months']} of {s['driver_months']} months).")
    st.info(headline(d["diff"], label, direction, alpha))

    variables = list(dict.fromkeys(d["diff"]["variable"]))
    choice = st.selectbox("Variable", variables, index=variables.index(RESPONSE) if RESPONSE in variables else 0,
                          format_func=lambda v: theme.series_name(v, label), key=f"{KEY}_variable")
    name = theme.series_name(choice, label)
    rows_d = d["diff"][d["diff"]["variable"] == choice]
    rows_l = d["levels"][d["levels"]["variable"] == choice]
    context = d["context"] if choice == RESPONSE else None
    theme.show(profile_figure(rows_d, rows_l, alpha, context), height=380,
               title=f"Heatwave intensity (month t−k) and {name} (month t)", key=f"{KEY}_profile")
    st.write(variable_sentence(rows_d, choice, label, direction, alpha))
    st.caption("How to read it: each bar is the rank correlation between the month-to-month change of the heatwave intensity "
               "and the change of the variable k months later (for the response, only between two consecutive measured "
               f"months). {STAR} and the warm colour mark the lags that pass the correction for the {len(rows_d)} lags tested, "
               f"{ECHO} and a lighter warm colour those that pass but are marked as a probable echo of a stronger lag; the "
               "dashed grey lines are the smallest correlation the pairs available could detect. The diamonds are the same "
               "correlation on the raw values: trend and season are shared, so it describes and does not test."
               + (" The dark dashed line is the correlation of the month-to-month change of the sea-surface temperature "
                  "anomaly with the change of the response, for context." if context is not None else ""))

    theme.show(heatmap_figure(d["diff"], label, alpha), height=110 + 38 * len(variables),
               title="Every variable at every lag (month-to-month changes)", key=f"{KEY}_heatmap")
    st.caption(f"Red: heatwaves go with an increase k months later; blue: with a decrease. {STAR}: passes the correction "
               "within its row. Empty cells had too few pairs to be tested.")

    st.markdown("**Granger causality**: do past heatwaves help to predict a variable beyond its own past?")
    gt = granger_table(d["granger"], label)
    st.write(granger_sentence(d["granger"], s["granger"]["variables"], label, alpha))
    if not gt.empty:
        theme.show(granger_figure(gt, alpha), height=110 + 38 * gt["variable"].nunique(),
                   title="Granger test, by variable and number of past months", key=f"{KEY}_granger")
    st.caption("Each series is tested on its longest run of consecutive months with a value (nothing filled), on "
               f"month-to-month changes; darker = smaller p; {STAR}: passes the correction within its row. Granger causality "
               "is about prediction, not about mechanism: a shared driver can produce it.")

    st.markdown(f"**Distributed-lag model (ARDL)**: the effect of heatwaves on {label}, lag by lag and summed.")
    a = s["ardl"]
    if d["ardl"] is not None:
        theme.show(ardl_figure(d["ardl"]), height=340, title=f"Change in {label} ({unit}) per 1 °C of peak heatwave intensity",
                   key=f"{KEY}_ardl")
        st.write(ardl_sentence(d["ardl"], label, unit, direction))
        st.caption(f"Fitted on {a['run_start']} to {a['run_end']} ({a['months']} consecutive measured months), with "
                   f"{a['response_lags']} past values of {label} and robust (HC1) errors. Descriptive: the coefficients of "
                   "neighbouring lags are correlated, so a single lag is not a finding on its own.")
    else:
        st.info(f"Not fitted: {a['reason']}.")

    limits = ["on month-to-month changes the rate of false positives of this correlation runs 1 to 3 points above the "
              "nominal level (autocorrelation left in the differences)"]
    limits += [f"the {x['variable'].lower()} is {x['reason']}" for x in s.get("excluded", [])]
    st.caption("Limits: " + "; ".join(limits) + ". " + echo_limit(s.get("driver_diff_acf1")))
    with st.expander("Tables"):
        st.dataframe(d["diff"], hide_index=True, use_container_width=True)
        _download(d["diff"], "ccf_results_diff.csv", "dl_diff")
        st.dataframe(d["levels"], hide_index=True, use_container_width=True)
        _download(d["levels"], "ccf_results.csv", "dl_levels")
        g = pd.DataFrame([{"variable": theme.series_name(v, label),
                           **{k: x.get(k) for k in ("status", "run_start", "run_end", "months", "reason")}}
                          for v, x in s["granger"]["variables"].items()])
        st.dataframe(g, hide_index=True, use_container_width=True)
        if not gt.empty:
            _download(gt, "granger_results.csv", "dl_granger")
        if d["ardl"] is not None:
            st.dataframe(d["ardl"], hide_index=True, use_container_width=True)
            _download(d["ardl"], "ardl_response.csv", "dl_ardl")
