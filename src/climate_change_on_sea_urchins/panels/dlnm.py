"""Panel of the distributed-lag non-linear model (`dlnm` in the engine): dlnm_summary.json, dlnm_lag_profile.csv,
dlnm_slice_lag.csv, dlnm_results.csv.

It mirrors the DLNM of the dashboard of the case (the cumulative change of the response by lag at the mean heatwave exposure, with
its interval) and adds the other two files the model writes there too: the change at each exposure for a few lags (slices) and the
whole surface exposure x lag. The effect is in the units of the response: the model is gaussian, so it is not a relative risk."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from . import theme

SECTION = "Heatwaves and response"
SLICE_COLUMNS = 3              # small panels to a row: readable on a narrow screen too


def _fmt(x: float) -> str:
    return f"{x:+.3g}"


def test_sentence(s: dict) -> str:
    """The verdict of the one test, from its values: its p comes from circular time shifts of the exposure."""
    t = s["test"]
    better = "fits" if t["p_value"] < s["alpha"] else "does not fit"
    detect = "" if t["p_value"] < s["alpha"] else " detectably"
    return (f"Over {s['months_used']} measured months ({s['first_month']} to {s['last_month']}), the model with the {s['exposure_label']} "
            f"of the month and of the {s['max_lag_months']} before it {better} {s['response_label']}{detect} better than the same "
            f"model without it (likelihood ratio {t['statistic']:.2f}; {t['surrogates_at_least_as_large']} of {t['surrogates']} "
            f"shifts of the exposure in time give one at least as large, p {theme.fmt_p(t['p_value'])}, at the level {s['alpha']:g}).")


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: the sentence of its one test; one test, nothing to correct."""
    return {"headline": test_sentence(json.loads((out / "dlnm_summary.json").read_text())), "passing": None,
            "note": "not counted: one test (its p from shifts of the exposure in time), no correction for many tests"}


def profile_sentence(s: dict) -> str:
    """The cumulative change at the reference exposure after the last lag, its interval, its direction, and the lags whose
    interval excludes 0 (descriptive)."""
    label, unit, lo, hi = s["response_label"], s["response_unit"], *s["final_ci"]
    worse = "lower" if s["adverse_direction"] == "decrease" else "higher"
    if lo <= 0 <= hi:
        direction = "; its interval includes 0"
    elif s["final_toward_adverse"]:
        direction = f", toward the adverse direction (a {worse} {label} is worse)"
    else:
        direction = f", away from the adverse direction (a {worse} {label} is worse)"
    lags = s["lags_whose_cumulative_ci_excludes_0"]
    where = (f"The interval of the cumulative change excludes 0 at lag{'s' if len(lags) > 1 else ''} {', '.join(map(str, lags))}"
             if lags else "The interval of the cumulative change includes 0 at every lag")
    return (f"At {s['intensity_ref']:.3g}, the mean exposure of the months with a heatwave, the change in {label} summed over lags "
            f"0 to {s['max_lag_months']} is {_fmt(s['final_cumulative_effect'])}{theme.unit_after(unit)} ({s['ci_level']:.0%} interval "
            f"{_fmt(lo)} to {_fmt(hi)}){direction}. {where} (descriptive: {s['max_lag_months'] + 1} intervals, not corrected).")


def _band(x, low, high, color, name):
    return go.Scatter(x=pd.concat([x, x[::-1]]), y=pd.concat([high, low[::-1]]), fill="toself", fillcolor=color, opacity=0.18,
                      line=dict(width=0), hoverinfo="skip", showlegend=False, name=name)


def profile_figure(profile: pd.DataFrame, s: dict) -> go.Figure:
    """The cumulative change by lag at the reference exposure, with its interval (the chart of the case)."""
    fig = go.Figure([_band(profile["lag"], profile["ci_lower"], profile["ci_upper"], theme.OCEAN, "interval"),
                     go.Scatter(x=profile["lag"], y=profile["cumulative_effect"], mode="lines+markers", name="cumulative change",
                                line=dict(color=theme.OCEAN, width=2))])
    fig.add_hline(y=0, line_dash="dash", line_color="grey")
    fig.update_xaxes(title_text="lag (months)", dtick=1 if s["max_lag_months"] <= 24 else None)
    fig.update_yaxes(title_text=theme.with_unit(f"cumulative change in {s['response_label']}", s["response_unit"]))
    return fig


def lag_figure(profile: pd.DataFrame, s: dict) -> go.Figure:
    """The change at each single lag at the reference exposure, with its interval."""
    fig = go.Figure(go.Bar(x=profile["lag"], y=profile["effect"], marker_color=theme.HEAT, name="change at this lag",
                           error_y=dict(type="data", symmetric=False, array=profile["effect_high"] - profile["effect"],
                                        arrayminus=profile["effect"] - profile["effect_low"], color="#495057")))
    fig.add_hline(y=0, line_color="grey")
    fig.update_xaxes(title_text="lag (months)", dtick=1 if s["max_lag_months"] <= 24 else None)
    fig.update_yaxes(title_text=theme.with_unit(f"change in {s['response_label']}", s["response_unit"]))
    return fig


def slice_figure(slices: pd.DataFrame, s: dict) -> go.Figure:
    """The change against the exposure, one small panel per chosen lag (SLICE_COLUMNS to a row, the same y scale), with its
    interval."""
    groups = list(slices.groupby("lag"))
    cols = min(SLICE_COLUMNS, len(groups))
    rows = -(-len(groups) // cols)
    fig = make_subplots(rows=rows, cols=cols, shared_yaxes="all", horizontal_spacing=0.04, vertical_spacing=0.18,
                        subplot_titles=[f"lag {lag}" for lag, _ in groups])
    for i, (lag, sub) in enumerate(groups):
        r, c = i // cols + 1, i % cols + 1
        fig.add_trace(_band(sub["intensity"], sub["low"], sub["high"], theme.RESPONSE, f"lag {lag} interval"), row=r, col=c)
        fig.add_trace(go.Scatter(x=sub["intensity"], y=sub["fit"], mode="lines", name=f"lag {lag}", showlegend=False,
                                 line=dict(color=theme.RESPONSE, width=2)), row=r, col=c)
        fig.add_hline(y=0, line_dash="dash", line_color="grey", row=r, col=c)
    for r in range(1, rows + 1):
        fig.update_yaxes(title_text=theme.with_unit(f"change in {s['response_label']}", s["response_unit"]), row=r, col=1)
    fig.update_xaxes(title_text=s["exposure_label"], row=rows, col=(cols + 1) // 2)
    return fig


def surface_figure(surface: pd.DataFrame, s: dict) -> go.Figure:
    """The whole surface: the change at each exposure (rows) and lag (columns), centred at 0 (no heatwave)."""
    grid = surface.pivot(index="intensity", columns="lag", values="fit")
    top = float(grid.abs().max().max()) or 1.0
    unit = theme.unit_text(s["response_unit"])
    fig = go.Figure(go.Heatmap(z=grid.to_numpy(), x=grid.columns, y=grid.index, colorscale=theme.DIVERGING, zmid=0, zmin=-top,
                               zmax=top, colorbar=dict(title=theme.with_unit("change", unit)),
                               hovertemplate="lag %{x}<br>exposure %{y:.2f}<br>change %{z:.3g}<extra></extra>"))
    fig.update_xaxes(title_text="lag (months)")
    fig.update_yaxes(title_text=s["exposure_label"])
    return fig


def render(out: Path, state: dict) -> None:
    s = json.loads((out / "dlnm_summary.json").read_text())
    profile = pd.read_csv(out / "dlnm_lag_profile.csv")
    slices = pd.read_csv(out / "dlnm_slice_lag.csv")
    surface = pd.read_csv(out / "dlnm_results.csv")
    label = s["response_label"]
    st.write(f"Does a month with a heatwave change {label} in that month and the following {s['max_lag_months']}, and does the "
             "change depend on how strong the heatwave was? " + test_sentence(s))
    st.write(profile_sentence(s))
    theme.show(profile_figure(profile, s), height=380, key="dlnm_profile",
               title=f"Cumulative change in {label} by lag, at the mean heatwave exposure")
    theme.show(lag_figure(profile, s), height=320, key="dlnm_lags", title="Change at each lag, at the same exposure")
    st.caption(f"The first chart adds up the change from lag 0 to each lag; the second shows each lag on its own. Both are at "
               f"{s['intensity_ref']:.3g}, the mean exposure of the months with a heatwave, against a month without any "
               f"(exposure 0), with {s['ci_level']:.0%} intervals.")
    theme.show(slice_figure(slices, s), height=120 + 220 * -(-slices["lag"].nunique() // SLICE_COLUMNS), key="dlnm_slices",
               title="Change against the exposure, at a few lags")
    theme.show(surface_figure(surface, s), height=420, key="dlnm_surface", title="The whole surface: exposure x lag")
    st.caption("Red: the response is higher at that exposure and lag; blue: it is lower; white: no change, compared with a month "
               "without a heatwave (the same colours as the correlation maps: red up, blue down). "
               + (theme.adverse_caption(label, s.get("adverse_direction")) + " " if s.get("adverse_direction") else "")
               + "The slices are columns of the same surface, at the lags named.")
    with st.expander("Tables"):
        st.dataframe(profile, hide_index=True, use_container_width=True, column_config=theme.column_help(profile))
        st.download_button("Lag profile (CSV)", profile.to_csv(index=False), file_name="dlnm_lag_profile.csv", mime="text/csv",
                           key="dlnm_dl_profile", on_click="ignore")
        st.download_button("Slices (CSV)", slices.to_csv(index=False), file_name="dlnm_slice_lag.csv", mime="text/csv",
                           key="dlnm_dl_slices", on_click="ignore")
        st.download_button("Surface (CSV)", surface.to_csv(index=False), file_name="dlnm_results.csv", mime="text/csv",
                           key="dlnm_dl_surface", on_click="ignore")
    st.caption(f"Model: {s['model']}; cross-basis of {s['var_df']} x {s['lag_df']} degrees of freedom ({s['coefficients']} "
               f"coefficients). Limits: with few heatwaves the curve rests on a few extreme months; a month without the exposure "
               f"of the {s['max_lag_months']} before it is left out (nothing is set to 0); the effects by lag are descriptive, "
               "only the likelihood ratio is a test. Its p does not come from a chi-square, which ignores that months next to each "
               f"other are alike and would reject far too often: the same ratio is computed again with the exposure shifted in time "
               f"({s['test']['surrogates']} shifts, by more than {s['max_lag_months']} months, wrapping round the end; seed "
               f"{s['test']['seed']}), which keeps how each series depends on its own past and breaks only their alignment; the "
               "smallest possible p is 1 / (shifts + 1). An overall test can be significant with no single lag excluding 0, or "
               "the opposite: they answer different questions.")
