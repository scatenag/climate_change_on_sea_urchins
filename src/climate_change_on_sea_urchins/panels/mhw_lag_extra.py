"""Panel of the events analysis of the engine: the superposed epoch analysis around the heatwave peaks (`sea_results.csv`) and
the mixed-effects model of the response in the months after an event (`mixed_effects_summary.json`,
`mixed_effects_predictions.csv`). Mirrors the two charts of the dashboard of the case, drawn from the files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ..study_frames import adverse_sign
from .. import glossary
from . import theme

SECTION = "Heatwaves and response"
TERMS = {"lag_post_end": "months after the event (median intensity)",
         "intensity_max": "peak intensity of the event (first month after)",
         "lag_post_end:intensity_max": "months after × intensity"}
INTENSITY_COLORS = {10: "#f4a261", 50: theme.HEAT, 90: theme.HEAT_DARK}


def _parameters(out: Path) -> dict:
    return json.loads((out / "run.json").read_text())["parameters"]


def _unit(unit: str | None) -> str:
    return "" if unit in ("1", "", None) else f" {unit}"


def _months(n: int) -> str:
    return f"{n} month{'s' if n != 1 else ''}"


def sea_counts(sea: pd.DataFrame, alpha: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(lags tested, lags below the corrected threshold) of the composite: what its sentence and the card count."""
    tested = sea[sea["tested"].astype(bool)]
    return tested, tested[tested["p_bh"] < alpha]


def sea_sentence(sea: pd.DataFrame, info: dict, unit: str, sign: int, alpha: float) -> str:
    """What the composite says, from the values: events, lags tested, lags below the corrected threshold, and the lag where the
    composite is farthest from what chance gives (said in the adverse direction or not)."""
    tested, sig = sea_counts(sea, alpha)
    if tested.empty:
        return (f"{info['events_used']} heatwave events have a measurement in their window, but no lag has at least "
                f"{info['min_events_per_lag']} of them: nothing was tested.")
    pick = (sig if not sig.empty else tested).assign(gap=lambda d: (d["mean_response"] - d["null_mean"]).abs())
    # among significant lags the strongest evidence; with none, the largest departure (what the sentence says)
    top = (pick.sort_values(["p_bh", "gap"], ascending=[True, False]) if not sig.empty
           else pick.sort_values("gap", ascending=False)).iloc[0]
    gap = float(top["mean_response"] - top["null_mean"])
    lag = int(top["lag"])
    way = "the adverse direction" if sign * gap > 0 else "the favourable direction"
    when = "in the month of the peak" if lag == 0 else f"{_months(abs(lag))} {'after' if lag > 0 else 'before'} the peak"
    head = (f"{info['events_used']} heatwave events; {len(sig)} of {len(tested)} lags tested differ from chance after the "
            f"correction for {len(tested)} tests (Benjamini-Hochberg, p < {alpha:g}).")
    if sig.empty:
        return (f"{head} The largest departure, not significant, is {when}: {abs(gap):.3g}{_unit(unit)} "
                f"{'above' if gap > 0 else 'below'} what the same calendar months of other years give ({way}).")
    return (f"{head} The strongest is {when}: the response is {abs(gap):.3g}{_unit(unit)} {'above' if gap > 0 else 'below'} "
            f"what the same calendar months of other years give ({way}).")


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: the sentence of the composite around the heatwaves (the first of the
    panel), and its lags below the corrected threshold. The mixed-effects model is in the panel, not on the card."""
    p = _parameters(out)
    sea, summary = pd.read_csv(out / "sea_results.csv"), json.loads((out / "mixed_effects_summary.json").read_text())
    tested, sig = sea_counts(sea, summary["alpha"])
    head = sea_sentence(sea, summary["sea"], p["response_unit"], adverse_sign(p["adverse_direction"]), summary["alpha"])
    if tested.empty:
        return {"headline": head, "passing": None, "note": "no lag around the heatwaves could be tested"}
    return {"headline": head, "passing": len(sig), "of": len(tested), "label": "months around the heatwaves", "corrected": True}


def model_sentence(summary: dict, unit: str, sign: int) -> str:
    """What the mixed-effects model says, from the values; the reason when it was not fitted."""
    if summary["status"] != "fitted":
        return f"The mixed-effects model was not fitted: {summary['reason']}."
    tests = {t["term"]: t for t in summary["tests"]}
    lag, inten = tests["lag_post_end"], tests["intensity_max"]
    way = "toward the adverse direction" if sign * lag["coef"] > 0 else "away from the adverse direction"
    return (f"{summary['n_obs']} measurements in the {_months(summary['max_lag_months'])} after {summary['n_events']} events. "
            f"For an event of median intensity ({summary['centring']['intensity_max']:.2f} °C), the response moves "
            f"{abs(lag['coef']):.3g}{_unit(unit)} per month {way} "
            f"({'significant' if lag['significant'] else 'not significant'}, Bonferroni p {theme.fmt_p(lag['p_bonferroni'])}). "
            f"In the first month after the event, each °C more of peak intensity shifts the response by "
            f"{inten['coef']:+.3g}{_unit(unit)} ({'significant' if inten['significant'] else 'not significant'}, "
            f"Bonferroni p {theme.fmt_p(inten['p_bonferroni'])}).")


def sea_figure(sea: pd.DataFrame, label: str, unit: str, alpha: float) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.05)
    band = sea.dropna(subset=["boot_p025", "boot_p975"])
    sig = (sea["p_bh"] < alpha).to_numpy()
    fig.add_trace(go.Scatter(x=pd.concat([band["lag"], band["lag"][::-1]]), y=pd.concat([band["boot_p975"], band["boot_p025"][::-1]]),
                             fill="toself", fillcolor="rgba(173,181,189,0.35)", line=dict(width=0), hoverinfo="skip",
                             name="what chance gives (95%)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=sea["lag"], y=sea["null_mean"], mode="lines", line=dict(color=theme.NEUTRAL, dash="dash"),
                             name="chance, mean"), row=1, col=1)
    fig.add_trace(go.Scatter(x=sea["lag"], y=sea["mean_response"], mode="lines+markers", name=f"{label} around the peaks",
                             line=dict(color=theme.RESPONSE, width=2.5),
                             error_y=dict(type="data", symmetric=False, array=sea["ci_upper"] - sea["mean_response"],
                                          arrayminus=sea["mean_response"] - sea["ci_lower"], color="rgba(42,157,143,0.4)"),
                             marker=dict(size=[12 if s else 7 for s in sig],
                                         **theme.state_marker([theme.PASS if s else theme.NOT_PASS for s in sig])),
                             customdata=np.c_[sea["n"], sea["p_bh"].map(theme.p_text)],
                             hovertemplate="lag %{x}<br>%{y:.3g}<br>%{customdata[0]} events<br>p (BH): %{customdata[1]}<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(go.Bar(x=sea["lag"], y=sea["n"], marker_color=[theme.HEAT if t else theme.NEUTRAL for t in sea["tested"]],
                         name="events with a measurement", showlegend=False), row=2, col=1)
    for yref in ("y domain", "y2 domain"):
        fig.add_shape(type="line", x0=0, x1=0, y0=0, y1=1, xref="x", yref=yref, line=dict(color=theme.HEAT_DARK, dash="dot"))
    fig.update_yaxes(title_text=theme.with_unit(label, unit), row=1, col=1)
    fig.update_yaxes(title_text="events", row=2, col=1)
    fig.update_xaxes(title_text="months from the heatwave peak (0 = the month of the peak)", dtick=1, row=2, col=1)
    return fig


def predictions_figure(pred: pd.DataFrame, label: str, unit: str) -> go.Figure:
    fig = go.Figure()
    for (pct, inten), g in pred.groupby(["intensity_percentile", "intensity_max"], sort=True):
        fig.add_trace(go.Scatter(x=g["lag_post_end"], y=g["predicted_response"], mode="lines+markers",
                                 name=f"{inten:.2f} °C ({int(pct)}th percentile of the events)",
                                 line=dict(color=INTENSITY_COLORS.get(int(pct), theme.HEAT), width=2.5)))
    fig.update_xaxes(title_text="months after the end of the event", dtick=1)
    fig.update_yaxes(title_text=theme.with_unit(f"predicted {label}", unit))
    return fig


def coefficients(summary: dict) -> pd.DataFrame:
    interest = {t["term"]: t for t in summary["tests"]}
    rows = []
    for term, coef in summary["params"].items():
        t = interest.get(term)
        rows.append({"term": TERMS.get(term, term), "coefficient": coef, "standard error": summary["bse"].get(term, np.nan),
                     "p": summary["pvalues"].get(term, np.nan), "p (Bonferroni, 3 tests)": t["p_bonferroni"] if t else np.nan,
                     "tested": "yes" if t else "no (adjustment)"})
    return pd.DataFrame(rows)


def render(out: Path, state: dict) -> None:
    p = _parameters(out)
    label, unit, sign = p["response_label"], p["response_unit"], adverse_sign(p["adverse_direction"])
    sea = pd.read_csv(out / "sea_results.csv")
    summary = json.loads((out / "mixed_effects_summary.json").read_text())
    info, alpha = summary["sea"], summary["alpha"]
    st.markdown("##### What happens to the response around a heatwave?")
    st.write("Each heatwave is lined up on the month of its peak, and the response is averaged month by month, from "
             f"{info['lags'][0]} to +{info['lags'][-1]} months (the teal line). The grey band is what the same calendar months "
             "of other years give, picked at random: where the line leaves the band, the months around heatwaves differ from "
             "ordinary months of the same season. " + sea_sentence(sea, info, unit, sign, alpha))
    theme.show(sea_figure(sea, label, unit, alpha), height=460, key="mhw_lag_extra_sea")
    st.caption(f"Superposed epoch analysis (lag 0 = the calendar month of the peak). Larger dark-green points: lags below p = {alpha:g} "
               f"after the Benjamini-Hochberg correction over the {int(sea['tested'].sum())} lags tested, light grey the "
               "others; whiskers: 95% interval "
               f"of the mean; bars below: how many events have a measurement at each lag (a lag with fewer than "
               f"{info['min_events_per_lag']} is not tested, grey). The chance band comes from {info['bootstrap']} random draws "
               f"(seed {info['seed']}) of the same calendar months in another year, up to {info['null_window_years']} years "
               "away, with one shift for all the events of a peak year, so the seasonal cycle of the response cannot pass for "
               f"an effect ({info['null_draws_onto_event_years']:.0%} of the draws land in years that have heatwaves of their own"
               + (f"; near the edge of the record, years {', '.join(map(str, info['null_edge_years']))} are shifted to one "
                  "side only" if info["null_edge_years"] else "") + ").")
    st.caption(f"Limits: events close in time share the same measurements ({info['shared_measurements']} measurements count for "
               "more than one event), so the events are not independent; the composite describes, it is not a model of the "
               "response.")
    with st.expander("Data of the chart"):
        theme.dataframe(sea, column_config={"lag": st.column_config.Column(help=glossary.definition("Superposed epoch analysis"))})
        st.download_button("Download CSV", sea.to_csv(index=False), "sea_results.csv", "text/csv", key="mhw_lag_extra_sea_csv")

    st.markdown("##### After the event: does the response depend on how strong it was?")
    st.write("A mixed-effects model follows each event for the months after it ends, and asks whether the response changes "
             "with the months passed and with the event's peak intensity (each event has its own baseline level). "
             + model_sentence(summary, unit, sign))
    if summary["status"] != "fitted":
        return
    pred = pd.read_csv(out / "mixed_effects_predictions.csv")
    theme.show(predictions_figure(pred, label, unit), height=380, key="mhw_lag_extra_model")
    weights = ", ".join(f"{k} {v:.0%}" for k, v in summary["season_weights"].items())
    st.caption("Predicted response after a weak, a typical and a strong event (10th, 50th and 90th percentile of the peak "
               "intensity of the events, °C above the 90th-percentile threshold, not above the climatology), for an event of "
               f"median duration ({summary['duration_days_median']:.0f} days), averaged over the seasons as often as they occur "
               f"in the measurements ({weights}). Three terms are tested (months "
               "after, intensity, their interaction), with Bonferroni over three; the others adjust the model and are not tested. "
               "In the model the intensity is measured from the events' median and the months from the first month after the "
               "event, so its coefficients are the slope for a typical event and the effect of intensity in that first month."
               + (f" {summary['shared_measurements']} measurements follow more than one event and enter the model once for each: "
                  "the model treats them as separate observations." if summary.get("shared_measurements") else ""))
    with st.expander("Coefficients of the model"):
        t = coefficients(summary)
        st.dataframe(theme.styled(t, {"coefficient": "{:.4g}", "standard error": "{:.3g}"}),
                     hide_index=True, use_container_width=True, placeholder=theme.MISSING,
                     column_config=theme.column_help(t, {"p": "p value"}))
        st.download_button("Download CSV", pred.to_csv(index=False), "mixed_effects_predictions.csv", "text/csv",
                           key="mhw_lag_extra_pred_csv")
