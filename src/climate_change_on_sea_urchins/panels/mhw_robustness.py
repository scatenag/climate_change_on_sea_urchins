"""Panel of the robustness battery of the engine (mhw_robustness.run_in_study): five checks of the heatwave -> response
relation from different angles, a verdict per check from its values, and the chart of each, as in the dashboard of the case."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import glossary
from . import theme

SECTION = "Heatwaves and response"
KEY = "mhw_robustness"
STAR = theme.STAR
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
METHODS = {"severe": ("Severe heatwaves only", "Do only the strongest heatwaves leave a mark?"),
           "summer": ("Warm-season temperature", "Does a warmer than usual warm season, heatwave or not, come before a change?"),
           "ml": ("Machine learning", "Do all lagged heatwave values together improve a prediction of later months the "
                                         "model has not seen?"),
           "ccm": ("Convergent cross mapping", "Does the response carry a trace of the heatwave dynamics (non-linear)?"),
           "wavelet": ("Wavelet coherence", "Do the two series oscillate together at periods of a few months?")}


def _read_csv(out: Path, name: str) -> pd.DataFrame | None:
    return pd.read_csv(out / name) if (out / name).is_file() else None


def _read_json(out: Path, name: str):
    return json.loads((out / name).read_text()) if (out / name).is_file() else None


def season_name(months: list[int]) -> str:
    return f"{MONTHS[months[0] - 1]}–{MONTHS[months[-1] - 1]}"


def _worse(direction: str, r: float) -> str:
    return "worse" if ((r < 0) if direction == "decrease" else (r > 0)) else "better"


def lag_verdict(table: pd.DataFrame, r: str, p_bh: str, label: str, direction: str, alpha: float) -> str:
    """A lag family in one sentence: how many lags pass the correction and, for the strongest, the direction."""
    tested = table[table[p_bh].notna()]
    sig = tested[tested[p_bh] < alpha]
    if sig.empty:
        return f"0 of {len(tested)} lags pass the correction."
    best = sig.loc[sig[p_bh].idxmin()]
    return (f"{len(sig)} of {len(tested)} lags pass the correction; the strongest at {int(best['lag'])} months "
            f"(r = {best[r]:+.2f}), toward a {_worse(direction, best[r])} {label}.")


def ml_verdict(ml: dict) -> str:
    d = ml["cv_r2_with_mhw_mean"] - ml["cv_r2_trend_only_mean"]
    k, n = sum(a > b for a, b in zip(ml["cv_r2_with_mhw"], ml["cv_r2_trend_only"])), len(ml["cv_r2_with_mhw"])
    change = "improves" if d > 0 else "does not improve"
    return (f"Adding the heatwave values {change} the out-of-sample R² on average ({ml['cv_r2_trend_only_mean']:.2f} → "
            f"{ml['cv_r2_with_mhw_mean']:.2f}, {d:+.2f}); better in {k} of {n} blocks.")


def ccm_verdict(ccm: pd.DataFrame) -> str:
    fwd, rev = ccm["skill_mhw_to_response"], ccm["skill_response_to_mhw"]
    rises = fwd.iloc[-1] > fwd.iloc[0]
    above = fwd.iloc[-1] > rev.iloc[-1]
    text = (f"The skill that points to heatwaves acting on the response goes from {fwd.iloc[0]:.2f} to {fwd.iloc[-1]:.2f} as "
            f"the library grows, against {rev.iloc[-1]:.2f} in the reverse direction")
    if rises and above:
        return text + ": the pattern expected if heatwaves drove the response (rising, and above the reverse)."
    return text + ": not the pattern expected if heatwaves drove the response" + \
        (" (it does not rise)." if not rises else " (it is not above the reverse).")


def wavelet_verdict(w: dict, alpha: float) -> str:
    beyond = w["p_value"] < alpha
    return (f"Mean coherence {w['observed_mean_coherence']:.3f} against {w['null_mean']:.3f} ± {w['null_sd']:.3f} for "
            f"{w['n_surrogates']} shifted series (p {theme.fmt_p(w['p_value'])}): "
            + ("above what chance gives." if beyond else "not distinguishable from chance."))


def battery_table(arms: dict, files: dict, label: str, direction: str, alpha: float) -> pd.DataFrame:
    rows = []
    for key, (name, question) in METHODS.items():
        a = arms[key]
        if a["status"] != "runs":
            verdict = f"not run: {a['reason']}"
        elif key == "severe":
            verdict = lag_verdict(files["severe"], "r_diff", "p_diff_bh", label, direction, alpha)
        elif key == "summer":
            verdict = lag_verdict(files["summer"], "r", "p_bh", label, direction, alpha)
        elif key == "ml":
            verdict = ml_verdict(files["ml"])
        elif key == "ccm":
            verdict = ccm_verdict(files["ccm"])
        else:
            verdict = wavelet_verdict(files["wavelet"], alpha)
        rows.append({"check": name, "question": question, "result": verdict,
                     "tests": a.get("tests", 0) if a["status"] == "runs" else 0})
    return pd.DataFrame(rows)


def lag_figure(table: pd.DataFrame, r: str, p_bh: str, alpha: float, levels: str | None = None) -> go.Figure:
    sig = table[p_bh] < alpha
    fig = go.Figure(go.Bar(x=table["lag"], y=table[r], name="month-to-month changes" if levels else "Spearman r",
                           marker=theme.state_marker(np.where(sig, theme.PASS, theme.NOT_PASS)), text=np.where(sig, STAR, ""),
                           textposition="outside"))
    if levels:
        fig.add_trace(go.Scatter(x=table["lag"], y=table[levels], name="levels (descriptive)", mode="lines+markers",
                                 line=dict(color=theme.DESCRIPTIVE, dash="dot", width=1.5), marker=dict(symbol="diamond", size=7)))
    fig.add_hline(y=0, line_color="#495057", line_width=0.8)
    fig.update_xaxes(title_text="lag (months)", dtick=1)
    fig.update_yaxes(title_text="Spearman r")
    return fig


def importance_figure(imp: pd.DataFrame) -> go.Figure:
    top = imp.head(10).iloc[::-1]
    colors = [theme.HEAT if f.startswith("mhw_") else theme.NEUTRAL for f in top["feature"]]
    fig = go.Figure(go.Bar(x=top["permutation_importance"], y=[theme.feature_name(f) for f in top["feature"]], orientation="h",
                           marker_color=colors))
    fig.update_xaxes(title_text="loss of R² when the feature is shuffled")
    fig.update_layout(hovermode="closest")
    return fig


def ccm_figure(ccm: pd.DataFrame, label: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ccm["lib_length"], y=ccm["skill_mhw_to_response"], name=f"heatwaves → {label}",
                             line=dict(color=theme.HEAT, width=2.5)))
    fig.add_trace(go.Scatter(x=ccm["lib_length"], y=ccm["skill_response_to_mhw"], name=f"{label} → heatwaves (reverse)",
                             line=dict(color=theme.OCEAN, width=2)))
    fig.update_xaxes(title_text="library length (months)")
    fig.update_yaxes(title_text="cross-map skill (ρ)")
    return fig


def wavelet_figure(w: dict) -> go.Figure:
    fig = go.Figure(go.Histogram(x=w["null_stats"], nbinsx=40, marker_color=theme.NEUTRAL, name="shifted series"))
    fig.add_shape(type="line", x0=w["observed_mean_coherence"], x1=w["observed_mean_coherence"], y0=0, y1=1, yref="paper",
                  line=dict(color=theme.HEAT, width=3))
    fig.add_annotation(x=w["observed_mean_coherence"], y=1, yref="paper", text="observed", showarrow=False, yshift=10,
                       font=dict(color=theme.HEAT))
    fig.update_xaxes(title_text="mean coherence in the band")
    fig.update_yaxes(title_text="shifted series")
    fig.update_layout(hovermode="closest")
    return fig


def _download(frame: pd.DataFrame, name: str, key: str) -> None:
    st.download_button(f"Download {name}", frame.to_csv(index=False).encode(), name, "text/csv", key=f"{KEY}_{key}")


def coverage_sentence(s: dict) -> str:
    """How many of the five checks could run, and the tests they perform together."""
    ran = [k for k in METHODS if s["arms"][k]["status"] == "runs"]
    return f"{len(ran)} of the {len(METHODS)} checks could run on this study; together they perform {s['tests']['performed']} tests."


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: how many checks ran; each check answers on its own (its table says
    each result), so nothing is summed."""
    return {"headline": coverage_sentence(_read_json(out, "mhw_robustness_summary.json")), "passing": None,
            "note": "not counted: five checks, each answering on its own (the table of the panel says each result)"}


# The glossary's word of a short label of one table (`theme.column_help`): the summer table's bare "r" and "p" are Spearman's
TABLE_TERMS = {"summer": {"r": "Correlation (Spearman's r)", "p": "p value"}}


def render(out: Path, state: dict) -> None:
    s = _read_json(out, "mhw_robustness_summary.json")
    params = json.loads((out / "run.json").read_text())["parameters"]
    label, direction = params["response_label"], params["adverse_direction"]
    arms, alpha, L = s["arms"], s["alpha"], s["max_lag_months"]
    files = {"severe": _read_csv(out, "robustness_severe_ccf.csv"), "summer": _read_csv(out, "robustness_summer_temp.csv"),
             "ml": _read_json(out, "robustness_ml_cv_r2.json"), "importance": _read_csv(out, "robustness_ml_importance.csv"),
             "ccm": _read_csv(out, "robustness_ccm.csv"), "wavelet": _read_json(out, "robustness_wavelet.json")}
    st.write(f"**What this shows.** The same question — do heatwaves come before a change in {label}? — asked five "
             f"different ways, so that a link (or its absence) does not rest on one method. {coverage_sentence(s)}")
    table = battery_table(arms, files, label, direction, alpha)
    st.table(table.set_index("check"))
    st.caption("Each check answers on its own; with several checks, one positive result by chance is more likely than with "
               "one, so count the tests. Machine learning and cross mapping describe and do not test.")

    st.markdown("**1 · Severe heatwaves only**")
    a = arms["severe"]
    if a["status"] == "runs":
        theme.show(lag_figure(files["severe"], "r_diff", "p_diff_bh", alpha, levels="r_raw"), height=320,
                   title=f"Severe and Extreme heatwaves (month t−k) and {label} (month t)", key=f"{KEY}_severe")
        st.caption(f"Only heatwaves of category Severe or Extreme count ({a['events']} events in {a['months']} months); "
                   f"bars on month-to-month changes, corrected over the lags: {theme.key_caption(echoes=False)} Most months have no severe "
                   f"heatwave, so a lag is tested only with at least {a['min_pairs_changing']} pairs where the severe value changes; "
                   f"the other lags have no bar. The ARIMA pre-whitened arm is {a['arima']['reason']}.")
    else:
        st.info(f"Not run: {a['reason']}.")

    a = arms["summer"]
    st.markdown(f"**2 · Warm-season temperature ({season_name(a['months'])})**")
    if a["status"] == "runs":
        theme.show(lag_figure(files["summer"], "r", "p_bh", alpha), height=320,
                   title=f"Warm-season temperature anomaly and {label} k months after {a['reference_day']}", key=f"{KEY}_summer")
        st.caption(f"No heatwave detection at all: the mean temperature of {season_name(a['months'])} ({a['months_basis']}), "
                   "minus its 25-month running trend, one value per year, against the response k months after the middle of "
                   f"the season. Each year gives one pair per lag, so the number of pairs is a number of years. Corrected over "
                   f"the lags: {theme.key_caption(echoes=False)} At lag 0 the season still includes the month after the response month, so "
                   "that pair is not entirely earlier than the response.")
    else:
        st.info(f"Not run: {a['reason']}.")

    st.markdown("**3 · Machine learning: all lags at once**")
    a = arms["ml"]
    if a["status"] == "runs":
        ml = files["ml"]
        c1, c2, c3 = st.columns(3)
        c1.metric("R² on later months, trend and season", f"{ml['cv_r2_trend_only_mean']:.2f}",
                  help=glossary.help_for("R² on later months, trend and season"))
        c2.metric("… plus heatwaves", f"{ml['cv_r2_with_mhw_mean']:.2f}", help=glossary.help_for("… plus heatwaves"),
                  delta=f"{ml['cv_r2_with_mhw_mean'] - ml['cv_r2_trend_only_mean']:+.2f}")
        c3.metric("Blocks improved", f"{a['blocks_improved']} of {a['blocks']}")
        theme.show(importance_figure(files["importance"]), height=340, title="What the random forest relies on (top 10)",
                   key=f"{KEY}_importance")
        st.caption(f"Peak intensity and heatwave days at lags 0–{L} ({2 * (L + 1)} features, warm colour) next to time and "
                   f"season (grey), {ml['n_obs']} measured months, scored on blocks of later months it has not seen (gradient "
                   f"boosting); the importance is how much R² drops when one feature is shuffled ({ml['permutation_repeats']} "
                   "shuffles, random forest).")
    else:
        st.info(f"Not run: {a['reason']}.")

    st.markdown("**4 · Convergent cross mapping**")
    a = arms["ccm"]
    if a["status"] == "runs":
        theme.show(ccm_figure(files["ccm"], label), height=320, title="Cross-map skill by library length", key=f"{KEY}_ccm")
        st.caption(f"Sugihara et al. (2012), on {a['run_start']}–{a['run_end']} ({a['run_months']} consecutive measured "
                   f"months; embedding E = {a['E']}, τ = {a['tau']}). If heatwaves drove the response, the warm line would rise "
                   "with the library and stay above the blue one. It is sensitive to the length of the series: a flat line on a "
                   "few years does not exclude a link.")
    else:
        st.info(f"Not run: {a['reason']}.")

    a = arms["wavelet"]
    st.markdown(f"**5 · Wavelet coherence ({a['band_months'][0]}–{a['band_months'][1]} months)**")
    if a["status"] == "runs":
        w = files["wavelet"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Observed coherence", f"{w['observed_mean_coherence']:.3f}", help=glossary.help_for("Observed coherence"))
        c2.metric("Shifted series", f"{w['null_mean']:.3f} ± {w['null_sd']:.3f}")
        c3.metric("p", theme.p_text(w['p_value']), help=glossary.definition("p value"))
        theme.show(wavelet_figure(w), height=300, title="Observed coherence against the shifted series", key=f"{KEY}_wavelet")
        st.caption(f"On {a['run_start']}–{a['run_end']} ({a['run_months']} consecutive measured months). The response is "
                   f"shifted in time {w['n_surrogates']} times by at least 12 months: each series keeps its own rhythm, the link "
                   "between them is destroyed. The observed line far to the right of the grey bars would mean coupling.")
    else:
        st.info(f"Not run: {a['reason']}.")

    with st.expander("Tables"):
        _download(table, "robustness_battery.csv", "dl_battery")
        for key, name in (("severe", "robustness_severe_ccf.csv"), ("summer", "robustness_summer_temp.csv"),
                          ("importance", "robustness_ml_importance.csv"), ("ccm", "robustness_ccm.csv")):
            if files[key] is not None:
                theme.dataframe(files[key], TABLE_TERMS.get(key))
                _download(files[key], name, f"dl_{key}")
