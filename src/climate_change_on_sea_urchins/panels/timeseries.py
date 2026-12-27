"""Panel of the time series of the engine: the series month by month, their seasonal decomposition with the trend test, and
the PCA anomaly (`timeseries_series.csv`, `decomposition.csv`, `pca_anomaly.csv`, `timeseries_summary.json`)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from . import theme

SECTION = "Time series"
KEY = "timeseries"


def read(out: Path):
    summary = json.loads((out / "timeseries_summary.json").read_text())
    series = pd.read_csv(out / "timeseries_series.csv", parse_dates=["Datetime"])
    dec = pd.read_csv(out / "decomposition.csv", parse_dates=["Datetime"])
    pca = pd.read_csv(out / "pca_anomaly.csv", parse_dates=["Datetime"])
    obs_path = out / "timeseries_observations.csv"
    obs = pd.read_csv(obs_path, parse_dates=["Datetime"]) if obs_path.is_file() else None
    return summary, series, dec, pca, obs


def _num(v: float) -> str:
    return f"{v:+.3g}"


def trend_sentence(name: str, entry: dict, unit: str, alpha: float) -> str:
    """One series: its trend in units per decade with the modified Mann-Kendall p, or why it was not tested."""
    if not entry.get("decomposed"):
        return f"{name}: not decomposed ({entry['reason']})."
    t = entry["trend_test"]
    if not t["performed"]:
        return f"{name}: decomposed over {entry['run']['first']}–{entry['run']['last']}; trend not tested ({t['reason']})."
    u = f" {unit}" if unit else ""
    verdict = "below" if t["p_bh"] < alpha else "not below"
    gaps = f", {t['gaps']} months without a measurement in between" if t.get("gaps") else ""
    return (f"{name}: the trend changes by {_num(t['sen_slope_per_decade'])}{u} per decade over {t['first']}–{t['last']} "
            f"({t['n']} measured months{gaps}); modified Mann-Kendall p {theme.fmt_p(t['p_value'])}, after Benjamini-Hochberg "
            f"p {theme.fmt_p(t['p_bh'])}, {verdict} {alpha:g}.")


def trend_counts(summary: dict) -> tuple[int, int]:
    """(series with a trend after Benjamini-Hochberg, series tested): what the overview and the card count."""
    tests = summary["trend_tests"]
    return int(tests.get("significant_bh") or 0), int(tests["performed"] or 0)


def overview(summary: dict) -> str:
    """How many series have a trend: from the numbers of the tests."""
    tests = summary["trend_tests"]
    passing, performed = trend_counts(summary)
    n_series = len(summary["series"])
    decomposed = sum(1 for e in summary["series"].values() if e.get("decomposed"))
    head = (f"{decomposed} of {n_series} series decomposed ({summary['model']} model, period 12 months, each on its longest run "
            f"of consecutive months).")
    if not tests["performed"]:
        return head + " No series had enough measured months for a trend test."
    return head + (f" {passing} of {performed} tested series have a trend with Benjamini-Hochberg "
                   f"p below {summary['alpha']:g}.")


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: the overview, and the series with a trend (`trend_counts`)."""
    summary = json.loads((out / "timeseries_summary.json").read_text())
    passing, performed = trend_counts(summary)
    if not performed:
        return {"headline": overview(summary), "passing": None, "note": "no series tested for a trend"}
    return {"headline": overview(summary), "passing": passing, "of": performed, "label": "series with a trend", "corrected": True}


def pca_sentence(pca: dict) -> str:
    if not pca["performed"]:
        return f"PCA anomaly not computed: {pca['reason']}."
    above = pca["months_above"]
    months = ", ".join(above[:8]) + (" …" if len(above) > 8 else "")
    return (f"{pca['months_scored']} months scored ({pca['first']}–{pca['last']}) in {pca['splits']} blocks of "
            f"{pca['block_months']} complete months; each block is rebuilt by a PCA learnt on all the complete months before it "
            f"(at least {pca['min_train_months']}); {len(above)} month(s) above the 95th percentile of the error"
            + (f": {months}." if above else "."))


def _shade_events(fig, events, split_date):
    for e in events:
        fig.add_shape(type="rect", x0=e["start"], x1=e["end"], y0=0, y1=1, xref="x", yref="paper",
                      fillcolor="rgba(231,111,81,0.13)", line_width=0, layer="below")
    if split_date:
        fig.add_shape(type="line", x0=split_date, x1=split_date, y0=0, y1=1, xref="x", yref="paper",
                      line=dict(dash="dash", color="#6c757d", width=1))


def series_figure(series: pd.DataFrame, obs, columns: list[str], names: dict, units: dict, *, rolling: bool, events: list,
                  split_date) -> go.Figure:
    """One row per series: the measured values (the response's filled months apart, its interval and its individual
    determinations), the centred moving average over them, the heatwaves shaded and the split date dashed."""
    fig = make_subplots(rows=len(columns), cols=1, shared_xaxes=True, vertical_spacing=0.04)
    for i, col in enumerate(columns, start=1):
        color = theme.RESPONSE if col == "response" else theme.color_of(col)
        if col == "response":
            if {"response_ci_lower", "response_ci_upper"} <= set(series.columns) and series["response_ci_upper"].notna().any():
                ci = series.dropna(subset=["response_ci_lower", "response_ci_upper"])
                fig.add_trace(go.Scatter(x=pd.concat([ci["Datetime"], ci["Datetime"][::-1]]),
                                         y=pd.concat([ci["response_ci_upper"], ci["response_ci_lower"][::-1]]), fill="toself",
                                         fillcolor="rgba(42,157,143,0.15)", line=dict(width=0), hoverinfo="skip", name="interval",
                                         showlegend=False), row=i, col=1)
            fig.add_trace(go.Scatter(x=series["Datetime"], y=series["response"], mode="lines+markers", name="measured (monthly mean)",
                                     line=dict(color=color, width=1.2), marker=dict(size=5), connectgaps=False), row=i, col=1)
            if series["response_filled"].notna().any():
                fig.add_trace(go.Scatter(x=series["Datetime"], y=series["response_filled"], mode="markers", name="filled (declared)",
                                         marker=dict(size=5, color="white", line=dict(color=theme.IMPUTED, width=1.2))), row=i, col=1)
            if obs is not None:
                fig.add_trace(go.Scatter(x=obs["Datetime"], y=obs["value"], mode="markers", name="individual determination",
                                         marker=dict(symbol="x", size=5, color=color, opacity=0.5)), row=i, col=1)
        else:
            fig.add_trace(go.Scatter(x=series["Datetime"], y=series[col], mode="lines", name=names[col], showlegend=False,
                                     line=dict(color=color, width=1.3)), row=i, col=1)
        if rolling:
            fig.add_trace(go.Scatter(x=series["Datetime"], y=series[f"{col}_rolling"], mode="lines", hoverinfo="skip",
                                     name="13-month moving average", showlegend=(i == 1),
                                     line=dict(color=color, width=2.6, dash="dot")), row=i, col=1)
        unit = theme.unit_text(units.get(col))
        fig.update_yaxes(title_text=names[col] + (f" ({unit})" if unit else ""), row=i, col=1)
    _shade_events(fig, events, split_date)
    return fig


def decomposition_figure(part: pd.DataFrame, color: str) -> go.Figure:
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=["Observed and Sen's trend line", "Trend", "Seasonal part", "Residual"])
    is_filled = part["filled"].astype(bool)
    filled = part[is_filled]
    # measured values on every month of the run, a filled one left empty: the line breaks there, never joins months apart
    fig.add_trace(go.Scatter(x=part["Datetime"], y=part["observed"].where(~is_filled), mode="lines+markers", marker=dict(size=3),
                             line=dict(color=color, width=1), name="observed", connectgaps=False), row=1, col=1)
    if not filled.empty:
        fig.add_trace(go.Scatter(x=filled["Datetime"], y=filled["observed"], mode="markers", name="filled (declared)",
                                 marker=dict(size=4, color="white", line=dict(color=theme.IMPUTED, width=1))), row=1, col=1)
    if part["sen_fit"].notna().any():
        fit = part.dropna(subset=["sen_fit"])
        fig.add_trace(go.Scatter(x=fit["Datetime"], y=fit["sen_fit"], mode="lines", name="Sen's slope (deseasonalised)",
                                 line=dict(color="#212529", width=1.5, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=part["Datetime"], y=part["trend"], mode="lines", line=dict(color=color, width=2.4), name="trend"), row=2, col=1)
    fig.add_trace(go.Scatter(x=part["Datetime"], y=part["seasonal"], mode="lines", line=dict(color=theme.OCEAN, width=1.2),
                             name="seasonal"), row=3, col=1)
    fig.add_trace(go.Bar(x=part["Datetime"], y=part["residual"], marker_color=theme.NEUTRAL, name="residual"), row=4, col=1)
    fig.update_layout(showlegend=False)
    return fig


def pca_figure(pca: pd.DataFrame, threshold: float) -> go.Figure:
    above = pca[pca["reconstruction_error"] > threshold]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pca["Datetime"], y=pca["reconstruction_error"], mode="lines", name="reconstruction error",
                             line=dict(color=theme.DEEP, width=1.4)))
    fig.add_trace(go.Scatter(x=above["Datetime"], y=above["reconstruction_error"], mode="markers", name="above the 95th percentile",
                             marker=dict(color=theme.BAD, size=9)))
    fig.add_hline(y=threshold, line=dict(color=theme.BAD, dash="dot", width=1))
    fig.update_yaxes(title_text="error (standardised units)")
    return fig


def render(out: Path, state: dict) -> None:
    summary, series, dec, pca, obs = read(out)
    label = summary["response_label"]
    columns = list(summary["series"])
    names = {c: theme.series_name(c, label) for c in columns}
    units = {c: e.get("unit") for c, e in summary["series"].items()}
    alpha = summary["alpha"]

    st.write("How each series moves month by month, which part of it repeats every year (the seasons) and which part is a "
             "slow change (the trend).")
    st.markdown("##### The series, month by month")
    c1, c2 = st.columns([3, 1])
    default = [c for c in (columns[0], "response") if c in columns]
    chosen = c1.multiselect("Series to show", columns, default=default, format_func=names.get, key=f"{KEY}_series")
    shade = c2.checkbox("Shade the heatwaves", value=True, key=f"{KEY}_shade")
    rolling = c2.checkbox("13-month moving average", value=True, key=f"{KEY}_rolling")
    if chosen:
        theme.show(series_figure(series, obs if "response" in chosen else None, chosen, names, units, rolling=rolling,
                                 events=summary["events"] if shade else [], split_date=summary["split_date"]),
                   height=max(300, 210 * len(chosen)), key=f"{KEY}_stack")
        st.caption("Points and lines: measured monthly values" + (" (hollow points: months filled as the study declares)"
                   if summary["imputation_declared"] else "") + ". Dotted: the centred moving average over 13 months, a smoothing "
                   "of the values above, not a fitted trend. Red bands: marine heatwaves."
                   + (" Dashed line: the split date of the study." if summary["split_date"] else ""))

    st.markdown("##### Seasonal decomposition and trend")
    st.write(overview(summary))
    decomposed = [c for c in columns if summary["series"][c].get("decomposed")]
    if decomposed:
        c1, c2 = st.columns([2, 2])
        col = c1.selectbox("Series", decomposed, format_func=names.get, key=f"{KEY}_dec_series")
        periods = ["all"] + [s for s in ("before", "after") if summary["sides"].get(s, {}).get(col, {}).get("decomposed")]
        period_names = {"all": "whole record", "before": f"before {summary['split_date']}", "after": f"from {summary['split_date']}"}
        period = c2.radio("Period", periods, format_func=period_names.get, horizontal=True, key=f"{KEY}_dec_period") if len(periods) > 1 else "all"
        part = dec[(dec["series"] == col) & (dec["period"] == period)]
        color = theme.RESPONSE if col == "response" else theme.color_of(col)
        theme.show(decomposition_figure(part, color), height=560, key=f"{KEY}_dec_chart")
        st.write(trend_sentence(names[col], summary["series"][col], theme.unit_text(units.get(col)), alpha))
    for c in columns:
        if not summary["series"][c].get("decomposed"):
            st.caption(trend_sentence(names[c], summary["series"][c], "", alpha))
    st.caption(f"How to read it: the observed series = trend + seasonal part + residual ({summary['model']} model; "
               "multiplicative: a product). The trend is a 12-month moving average: it describes, it does not prove a change. "
               "The trend test is Sen's slope of the series without its seasonal part, with the Mann-Kendall test corrected for "
               "the autocorrelation of the months (Hamed & Rao 1998), on measured months only; Benjamini-Hochberg over the series. "
               "Each series is decomposed on its longest run of consecutive months: nothing is filled that the study does not declare.")

    st.markdown("##### Unusual months (PCA anomaly)")
    st.write(pca_sentence(summary["pca"]))
    if summary["pca"]["performed"]:
        theme.show(pca_figure(pca, summary["pca"]["threshold_p95"]), height=300, key=f"{KEY}_pca")
        st.caption("Each month is described by all the series together; only complete months count (every series and a measured "
                   "response), so a block of 12 may span more than a year when months are missing. A principal component analysis "
                   "learnt on all the complete months before the block keeps 70% of their variance and rebuilds each month. A large "
                   "error: the series moved together in a way not seen before. It is a flag to look at, not a test, and it depends "
                   "on which series the study lists.")

    with st.expander("Tables and downloads"):
        rows = []
        for c in columns:
            e, t = summary["series"][c], summary["series"][c].get("trend_test", {})
            rows.append({"series": names[c], "unit": theme.unit_text(units.get(c)),
                         "decomposed over": f"{e['run']['first']}–{e['run']['last']}" if e.get("decomposed") else "—",
                         "measured months tested": t.get("n"), "Sen slope per decade": t.get("sen_slope_per_decade"),
                         "Mann-Kendall p (modified)": t.get("p_value"), "p after BH": t.get("p_bh"),
                         "why not": e.get("reason") or t.get("reason") or ""})
        table = pd.DataFrame(rows)
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.download_button("Trend tests (CSV)", table.to_csv(index=False).encode(), "trend_tests.csv", "text/csv", key=f"{KEY}_dl_tests")
        st.download_button("Decomposition of every series (CSV)", dec.assign(series=dec["series"].map(lambda c: theme.series_name(c, label)))
                           .to_csv(index=False).encode(), "decomposition.csv", "text/csv", key=f"{KEY}_dl_dec")
        st.download_button("Monthly series (CSV)", series.to_csv(index=False).encode(), "monthly_series.csv", "text/csv", key=f"{KEY}_dl_series")
