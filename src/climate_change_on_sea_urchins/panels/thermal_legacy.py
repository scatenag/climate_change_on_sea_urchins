"""Panel of the cumulative thermal dose (thermal_legacy in the engine): `thermal_legacy.csv`, `thermal_legacy_summary.json`,
`thermal_threshold_sensitivity.csv`. The charts of the heat-dose section of the case's dashboard: the per-window table with both
tests, the detrended correlation per window coloured by what survives, the detrended scatter of the strongest window; and the
dose series with the response and the threshold sensitivity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from .. import glossary
from . import theme

SECTION = "Heat dose"
ROBUST, RANK_ONLY, PARTIAL_ONLY = "both tests", "rank test only", "partial test only"
OPPOSITE, DISAGREE, NEITHER = "significant, opposite direction", "tests disagree in sign", "neither"
STATUS_COLORS = {ROBUST: theme.GOOD, RANK_ONLY: "#e9c46a", PARTIAL_ONLY: "#f4a261", OPPOSITE: "#7b6fb0", DISAGREE: "#5c677d",
                 NEITHER: theme.NEUTRAL}
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")


def read(out: Path):
    summary = json.loads((out / "thermal_legacy_summary.json").read_text())
    series = pd.read_csv(out / "thermal_legacy.csv", parse_dates=["Datetime"])
    sensitivity = pd.read_csv(out / "thermal_threshold_sensitivity.csv")
    return summary, series, sensitivity


def plain(text: str) -> str:
    """Text the study wrote, shown as it is: on one line (a line break could make a heading), every Markdown and HTML
    character escaped."""
    return "".join("\\" + c if c in "\\`*_{}[]()<>#+-=.!|~$" else c for c in " ".join(text.split()))


def categories(summary: dict) -> dict[str, list[int]]:
    """The windows in the categories the analysis writes: both tests agree after the correction, the rank test only, the partial
    test only, significant in the opposite direction, the tests disagree in sign, neither (ADR-0025, N2 of 31/12; a run written
    before has no partial-only or disagreement lists). The sentence, the colours and the card of the results at a glance all read
    them here."""
    return {ROBUST: list(summary["windows_robust"]), RANK_ONLY: list(summary["windows_suggestive_rank_only"]),
            PARTIAL_ONLY: list(summary.get("windows_partial_only", [])), OPPOSITE: list(summary["windows_opposite_direction"]),
            DISAGREE: list(summary.get("windows_sign_disagreement", [])), NEITHER: list(summary["windows_not_surviving"])}


def status_of(summary: dict) -> dict[int, str]:
    c = categories(summary)

    def one(w):
        return next((k for k in (ROBUST, RANK_ONLY, PARTIAL_ONLY, OPPOSITE, DISAGREE) if w in c[k]), NEITHER)
    return {int(r["window_months"]): one(r["window_months"]) for r in summary["per_window"]}


def _windows(ws) -> str:
    return ", ".join(f"{w} months" for w in sorted(ws)) if ws else "none"


def threshold_text(summary: dict) -> str:
    t = summary["threshold"]
    if t["method"] == "climatology_mmm":
        month = MONTHS[t["warmest_month"] - 1]
        off = f", {t['offset_degC']:+g} °C" if t["offset_degC"] else ""
        return (f"{summary['threshold_C']:.1f} °C: the mean of the warmest month ({month}) in the {t['baseline'][0]}–"
                f"{t['baseline'][1]} climatology of the site{off}. It is a threshold of the site, not a known limit of the species")
    return f"{summary['threshold_C']:.1f} °C, declared by the study (source: {plain(t['source'])})"


def sentence(summary: dict) -> str:
    worse = "lower" if summary["adverse_direction"] == "decrease" else "higher"
    lead = (f"Heat dose above {threshold_text(summary)}. A window counts when more heat goes with a {worse} response "
            f"(the direction the study calls worse), beyond the shared trend in time. ")
    c = categories(summary)
    return (lead + f"Both tests agree after correcting for the windows: {_windows(c[ROBUST])}; "
            f"rank test only: {_windows(c[RANK_ONLY])}; "
            + (f"partial test only: {_windows(c[PARTIAL_ONLY])}; " if c[PARTIAL_ONLY] else "")
            + (f"significant in the opposite direction, more heat with a better response: {_windows(c[OPPOSITE])}; " if c[OPPOSITE] else "")
            + (f"one test holds while the other's estimate goes the other way: {_windows(c[DISAGREE])}; " if c[DISAGREE] else "")
            + f"neither: {_windows(c[NEITHER])}."
            + (" One test alone is not a significant result: each test is corrected on its own." if c[RANK_ONLY] or c[PARTIAL_ONLY] or c[DISAGREE] else "")
            + (" Windows go in both directions: they are nested, so read them as a warning." if summary.get("verdict") == "mixed_directions" else ""))


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: the panel's sentence, and the windows where both tests agree after the
    correction (the rank test only, apart), from `categories`."""
    summary = json.loads((out / "thermal_legacy_summary.json").read_text())
    c = categories(summary)
    return {"headline": sentence(summary), "passing": len(c[ROBUST]), "of": len(summary["windows_tested"]),
            "label": "windows where both tests agree", "corrected": True, "note": glance_note(summary)}


def glance_note(summary: dict) -> str:
    c = categories(summary)
    return f"rank test only: {len(c[RANK_ONLY])}" + (f"; partial test only: {len(c[PARTIAL_ONLY])}" if c[PARTIAL_ONLY] else "")


def window_table(summary: dict) -> pd.DataFrame:
    status = status_of(summary)
    rows = []
    for r in sorted(summary["per_window"], key=lambda r: r["window_months"]):
        rows.append({"window (months)": int(r["window_months"]), "status": status[int(r["window_months"])],
                     "months used": int(r["n"]), "rank ρ (detrended)": r["detrended_spearman_r"],
                     "effective pairs": r["detrended_n_eff"], "rank p": r["detrended_p"],
                     "rank p (BH)": r["p_fdr"], "rank p (Bonferroni)": r["p_bonferroni"], "ΔR² (dose over time)": r["delta_r2"],
                     "AR(1) ρ of the errors": r["ar1_rho"], "partial p": r["partial_p_dose_given_time"],
                     "partial p (BH)": r["partial_p_fdr"], "partial p (Bonferroni)": r["partial_p_bonferroni"],
                     "dose–time collinearity": r["dose_time_collinearity"], "VIF": r["vif"]})
    return pd.DataFrame(rows)


def best_window(summary: dict) -> int:
    """The window of the scatter: the strongest robust one, else the strongest one-test-only one, else the strongest of all
    (smallest detrended p), as in the case's figure."""
    pool = (summary["windows_robust"] or summary["windows_suggestive_rank_only"] + summary.get("windows_partial_only", [])
            or [r["window_months"] for r in summary["per_window"]])
    rows = [r for r in summary["per_window"] if r["window_months"] in pool]
    return int(min(rows, key=lambda r: r["detrended_p"])["window_months"])


def bars_figure(summary: dict) -> go.Figure:
    status = status_of(summary)
    rows = sorted(summary["per_window"], key=lambda r: r["window_months"])
    fig = go.Figure()
    for s in (ROBUST, RANK_ONLY, PARTIAL_ONLY, OPPOSITE, DISAGREE, NEITHER):
        part = [r for r in rows if status[int(r["window_months"])] == s]
        if not part:
            continue
        fig.add_trace(go.Bar(x=[f"{int(r['window_months'])} months" for r in part], y=[r["detrended_spearman_r"] for r in part],
                             name=s, marker_color=STATUS_COLORS[s],
                             text=[f"rank p (Bonf.) {theme.fmt_p(r['p_bonferroni'])}"
                                   f"<br>partial p (Bonf.) {theme.fmt_p(r['partial_p_bonferroni'])}" for r in part],
                             textposition="outside", cliponaxis=False))
    fig.add_hline(y=0, line_color="#495057", line_width=1)
    fig.update_xaxes(categoryorder="array", categoryarray=[f"{int(r['window_months'])} months" for r in rows], title_text="window")
    fig.update_yaxes(title_text="rank ρ, detrended (dose vs response)")
    return fig


def scatter_figure(summary: dict, series: pd.DataFrame, window: int, label: str) -> go.Figure:
    x, y = series[f"dose_detrended_{window}m"], series[f"response_detrended_{window}m"]
    row = next(r for r in summary["per_window"] if r["window_months"] == window)
    fig = go.Figure(go.Scatter(x=x, y=y, mode="markers", name="month", marker=dict(color=theme.DEEP, opacity=0.6, size=7),
                               customdata=series["Datetime"], hovertemplate="%{customdata|%b %Y}<br>dose %{x:.1f}<br>response %{y:.3g}"))
    # the partial OLS slope of the dose given time is the slope of these residuals (Frisch-Waugh-Lovell): from the file
    xs = np.array([np.nanmin(x), np.nanmax(x)])
    fig.add_trace(go.Scatter(x=xs, y=row["ols_slope_given_time"] * xs, mode="lines", name="OLS slope of the dose given time",
                             line=dict(color=theme.HEAT, width=2)))
    fig.add_hline(y=0, line_color="#ced4da", line_width=1)
    fig.add_vline(x=0, line_color="#ced4da", line_width=1)
    fig.update_xaxes(title_text=f"dose, {window} months, trend removed (°C·days per year)")
    fig.update_yaxes(title_text=f"{label}, trend removed")
    return fig


def series_figure(series: pd.DataFrame, summary: dict, label: str, unit: str) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    shades = ["#f4a261", "#e76f51", "#9d0208", "#6a040f", "#370617", "#d00000", "#dc2f02", "#e85d04", "#f48c06", "#faa307"]
    for i, w in enumerate(summary["windows_months"]):
        fig.add_trace(go.Scatter(x=series["Datetime"], y=series[f"dose_{w}m"], name=f"dose, {w} months", mode="lines+markers",
                                 marker=dict(size=4), line=dict(color=shades[i % len(shades)], width=1.5)), secondary_y=True)
    fig.add_trace(go.Scatter(x=series["Datetime"], y=series[label], name=label, mode="markers",
                             marker=dict(color=theme.RESPONSE, size=6)), secondary_y=False)
    fig.update_yaxes(title_text=theme.with_unit(label, unit), secondary_y=False)
    fig.update_yaxes(title_text="dose (°C·days per year)", secondary_y=True, showgrid=False)
    return fig


def sensitivity_figure(sens: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    shades = ["#f4a261", "#e76f51", "#9d0208", "#6a040f", "#370617"]
    for i, (w, part) in enumerate(sens.groupby("window_months")):
        fig.add_trace(go.Scatter(x=part["threshold_C"], y=part["detrended_spearman_r"], mode="lines+markers", name=f"{w} months",
                                 line=dict(color=shades[i % len(shades)]),
                                 marker=dict(size=[12 if s else 7 for s in part["bonferroni_survives"]],
                                             symbol=["diamond" if s else "circle" for s in part["bonferroni_survives"]])))
    fig.add_hline(y=0, line_color="#495057", line_width=1)
    fig.update_xaxes(title_text="threshold (°C)")
    fig.update_yaxes(title_text="rank ρ, detrended")
    return fig


def render(out: Path, state: dict) -> None:
    summary, series, sens = read(out)
    run = json.loads((out / "run.json").read_text())["parameters"]
    label, unit = run["response_label"], run["response_unit"]
    st.write("Does the heat the site accumulated over the months before each measurement go with the response, once both "
             "are freed of their shared trend in time? " + sentence(summary))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Threshold", f"{summary['threshold_C']:.1f} °C", help="The stress threshold above which the heat is accumulated. " + glossary.definition("Thermal dose"))
    c2.metric("Windows tested", len(summary["windows_tested"]))
    c3.metric("Both tests agree", len(categories(summary)[ROBUST]))
    c4.metric("Years above the threshold", len(summary["years_above_threshold"]))

    st.markdown("##### The dose before each measurement, with the response")
    theme.show(series_figure(series, summary, label, unit), height=340, key="thermal_legacy_series")
    st.caption("The dose of a month is the sum of the degrees above the threshold, day by day, over the window before it, "
               "expressed per year so that windows of different length compare. A month whose window the daily temperature "
               f"does not cover (at least {summary['min_window_coverage']:.0%} of its days) has no dose.")

    st.markdown("##### Each window, two tests")
    theme.show(bars_figure(summary), height=360, key="thermal_legacy_windows")
    st.caption("Bars: the rank correlation between dose and response after removing the linear trend in time from both. "
               "The colours are this panel's own key (two tests per window), not the ★ key of the lag charts. "
               "Green: both the rank test and the regression test (the dose added to time in a linear model) stay "
               f"below {summary['alpha']} after the Bonferroni correction over the windows, with more heat going with a worse "
               "response; yellow: the rank test only, a fragile result; orange: the regression test only, also fragile; purple: "
               "significant the other way round, more heat with a better response; slate: one test holds while the other's "
               "estimate goes the other way; grey: neither. Labels: both Bonferroni p values.")

    win = best_window(summary)
    status = status_of(summary)[win]
    st.markdown(f"##### The {win}-month window, trend removed ({status})")
    theme.show(scatter_figure(summary, series, win, label), height=340, key="thermal_legacy_scatter")
    row = next(r for r in summary["per_window"] if r["window_months"] == win)
    st.caption(f"Each point is a measured month: its dose and its response after removing the trend in time (ρ = "
               f"{row['detrended_spearman_r']:+.2f}, p {theme.fmt_p(row['detrended_p'])} before correction). The line has the slope of "
               "the dose in the regression on time and dose.")

    with st.expander("Per-window table"):
        table = window_table(summary)
        st.dataframe(theme.styled(table, {c: "{:.3g}" for c in table.columns if c not in ("window (months)", "status", "months used")}
                                  | {"ΔR² (dose over time)": "{:.1%}"}),
                     hide_index=True, use_container_width=True, placeholder=theme.MISSING, column_config=theme.column_help(table))
        st.download_button("Download the table (CSV)", table.to_csv(index=False).encode(), "thermal_dose_windows.csv", "text/csv",
                           key="thermal_legacy_download")

    st.markdown("##### Around the threshold")
    theme.show(sensitivity_figure(sens), height=300, key="thermal_legacy_sensitivity")
    st.caption("The same rank correlation with thresholds around the chosen one, at every window tested (diamonds: both tests "
               "survive Bonferroni over these thresholds). Descriptive: it shows whether the result hangs on the exact "
               "threshold, it is not a search for a better one.")
    with st.expander("Threshold sensitivity table"):
        theme.dataframe(sens)
        st.download_button("Download the table (CSV)", sens.to_csv(index=False).encode(), "thermal_dose_sensitivity.csv",
                           "text/csv", key="thermal_legacy_sens_download")

    st.caption("Limits: dose and time both grow over the years, so an effect beyond the trend is weak by construction (the "
               "collinearity and VIF in the table say how much). The months are not independent: the rank p counts the "
               "effective number of pairs (Pyper & Peterman 1998) and the regression has AR(1) errors, both on the measured "
               "months in date order, so approximate with months missing between measurements. A correlation here is an "
               "association with accumulated heat, not a proof that heat caused the change.")
