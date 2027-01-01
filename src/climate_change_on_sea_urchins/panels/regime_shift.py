"""Panel of the regime shift: the largest rank split (Pettitt, descriptive) of the response, of the annual heatwave series and
of each variable, the environmental index (PC1) and the early-warning signals (`regime_shift_summary.json`,
`regime_shift_changepoints.csv`, `regime_shift_stress_index.csv`). The charts of the "Regime shift" tab of the dashboard of
the case, section 3. The breaks drawn and the distance between them come from the tests that allow for autocorrelation
(`changepoint_response.json`, `mhw_annual_changepoint.json`), when they ran and are significant."""
from __future__ import annotations

import calendar
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ..study_frames import heatwave_year, year_label
from . import theme

SECTION = "Regime shift"
INDEX = "#6a4c93"


def qlr_breaks(out: Path) -> tuple[dict | None, dict | None]:
    """The QLR test of the monthly response and that of the heatwave days per year, when their analyses ran."""
    response = heat = None
    if (out / "changepoint_response.json").is_file():
        part = json.loads((out / "changepoint_response.json").read_text())["monthly_series"]
        response = None if "not_performed" in part else part
    if (out / "mhw_annual_changepoint.json").is_file():
        variants = json.loads((out / "mhw_annual_changepoint.json").read_text())["variants"]
        heat = next((v for v in variants if v["metric"] == "total_mhw_days_only"), None)
    return response, heat


def break_distance(response: dict | None, heat: dict | None, start_month: int = 1) -> int | None:
    """Years from the heatwave break to the break of the response (positive: the heatwaves changed first), each the first
    (heatwave) year of the new level; only when both tests ran and both breaks are significant (the heatwave one significant
    after Bonferroni over its two metrics, `mhw_annual_changepoint`)."""
    if response is None or heat is None or not (response["significant"] and heat["significant"]):
        return None
    return int(heatwave_year([response["break_date"]], start_month).iloc[0]) - int(heat["break_year"])


def distance_sentence(response: dict | None, heat: dict | None, label: str, start_month: int = 1) -> str | None:
    """What the two tests that allow for autocorrelation say about the order of the breaks, from their values."""
    if response is None or heat is None:
        return None
    d = break_distance(response, heat, start_month)
    if d is None:
        which = [name for name, part in ((f"the {label}", response), ("the heatwave days", heat)) if not part["significant"]]
        return f"No distance between the breaks is given: the change-point test finds no significant break in {' nor in '.join(which)}."
    when = (f"Heatwave days per year changed level from {year_label(int(heat['break_year']), start_month)}, the {label} from "
            f"{response['break_date'][:7]} "
            "(change-point tests that allow for autocorrelation): ")
    if d > 0:
        order = f"the heatwave break comes first, {d} yr before."
    elif d < 0:
        order = f"the break of the {label} comes first, {-d} yr before."
    else:
        order = "both fall in the same year."
    return when + order + " Nearness in time is not a test of cause."


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: the distance between the breaks when the panel gives it, otherwise
    its verdict; the splits are descriptive, nothing counted."""
    summary = json.loads((out / "regime_shift_summary.json").read_text())
    response, heat = qlr_breaks(out)
    start = summary.get("year_start_month", 1)             # the year start the panel reads
    return {"headline": distance_sentence(response, heat, summary["response_label"], start) or summary["verdict"], "passing": None,
            "note": "descriptive: no correction for many tests"}


def headline_metrics(summary: dict, distance: int | None) -> list[tuple[str, str]]:
    """The numbers shown big: the distance between two significant breaks of the tests that allow for autocorrelation, and
    the share of the index (not a test). A Pettitt split is descriptive and is never a metric."""
    out = []
    if distance is not None:
        first = "heatwaves first" if distance > 0 else (f"{summary['response_label']} first" if distance < 0 else "same year")
        out.append(("Years between the breaks", f"{abs(distance)} ({first})" if distance else first))
    if summary["multifactorial_stress_index"] is not None:
        out.append(("Environment in one index (PC1)", f"{summary['multifactorial_stress_index']['pc1_variance_explained'] * 100:.0f}%"))
    return out


def breaks_sentence(table: pd.DataFrame) -> str:
    """Where each variable split most, from the table: Pettitt is descriptive, so nothing is called significant."""
    env = table[table["kind"] == "environment"]
    if env.empty:
        return "No variable could be split."
    splits = ", ".join(f"{series} after {str(brk)[:7]} (p {theme.fmt_p(p)})" for series, brk, p in zip(env["series"], env["break"], env["p_value"]))
    return (f"Largest rank split of each variable: {splits}. Descriptive: the Pettitt test treats consecutive years as "
            "independent, which they are not, so these p values are too small.")


def year_sentence(start_month: int) -> str:
    """What a year is on these charts, when it does not start in January."""
    if start_month == 1:
        return ""
    return (f" A year runs from {calendar.month_name[start_month]} to {calendar.month_name[start_month - 1]} and is named by the "
            "year it starts in.")


def _month_x(date: str, start_month: int = 1) -> float:
    """A month on the yearly axis, where (heatwave) year Y spans Y - 0.5 to Y + 0.5: the start of the month."""
    return int(heatwave_year([date], start_month).iloc[0]) - 0.5 + (int(date[5:7]) - start_month) % 12 / 12


def exposure_figure(summary: dict, response: dict | None = None, heat: dict | None = None) -> go.Figure | None:
    """Heatwave days per year (bars) and the yearly mean of the response (line), with the breaks of the tests that allow for
    autocorrelation when significant, each at the start of the first year or month of the new level."""
    days = summary["annual_heatwaves"].get("heatwave days per year")
    resp = pd.DataFrame(summary["response_monthly"])
    start = summary.get("year_start_month", 1)             # a run before ADR-0026: calendar years
    if days is None and resp.empty:
        return None
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if days is not None:
        fig.add_trace(go.Bar(x=days["years"], y=days["values"], name="heatwave days per year", marker_color=theme.HEAT, opacity=0.45),
                      secondary_y=False)
    if not resp.empty:
        yearly = resp.assign(year=heatwave_year(resp["dates"], start)).groupby("year")["values"].mean()
        fig.add_trace(go.Scatter(x=yearly.index, y=yearly.values, mode="lines+markers", name=f"{summary['response_label']} (yearly mean)",
                                 line=dict(color=theme.RESPONSE, width=2)), secondary_y=True)
    if heat is not None and heat["significant"]:
        x = int(heat["break_year"]) - 0.5
        fig.add_shape(type="line", xref="x", yref="paper", x0=x, x1=x, y0=0, y1=1, line=dict(color=theme.HEAT_DARK, width=2, dash="dash"))
    if response is not None and response["significant"]:
        x = _month_x(response["break_date"], start)
        fig.add_shape(type="line", xref="x", yref="paper", x0=x, x1=x, y0=0, y1=1, line=dict(color=theme.DEEP, width=2, dash="dash"))
    fig.update_yaxes(title_text="heatwave days", secondary_y=False)
    fig.update_yaxes(title_text=summary["response_label"], secondary_y=True, showgrid=False)
    if start != 1:
        years = sorted(set(days["years"] if days is not None else []) | set(int(y) for y in (yearly.index if not resp.empty else [])))
        fig.update_xaxes(tickvals=years, ticktext=[year_label(y, start) for y in years])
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


def environment_figure(annual: dict, start_month: int = 1) -> go.Figure:
    """The yearly means of each variable; no break is drawn, since the only test of them here is descriptive."""
    names = list(annual)
    fig = make_subplots(rows=len(names), cols=1, shared_xaxes=True, vertical_spacing=0.06, subplot_titles=names)
    for i, name in enumerate(names, start=1):
        a = annual[name]
        fig.add_trace(go.Scatter(x=a["years"], y=a["values"], mode="lines+markers", name=name, showlegend=False,
                                 line=dict(color=theme.color_of(name), width=1.8)), row=i, col=1)
        if start_month != 1:
            fig.update_xaxes(tickvals=a["years"], ticktext=[year_label(y, start_month) for y in a["years"]], row=i, col=1)
    return fig


def ews_figure(ews: dict) -> go.Figure:
    dates = pd.to_datetime(ews["dates"])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=(f"variance (Kendall τ = {ews['variance_kendall_tau']:+.2f}, p {theme.fmt_p(ews['variance_p'])})",
                                        f"lag-1 autocorrelation (Kendall τ = {ews['ar1_kendall_tau']:+.2f}, p {theme.fmt_p(ews['ar1_p'])})"))
    fig.add_trace(go.Scatter(x=dates, y=ews["variance"], mode="lines", line=dict(color=theme.OCEAN, width=2), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=ews["ar1"], mode="lines", line=dict(color=theme.DEEP, width=2), showlegend=False), row=2, col=1)
    return fig


def render(out: Path, state: dict) -> None:
    summary = json.loads((out / "regime_shift_summary.json").read_text())
    table = pd.read_csv(out / "regime_shift_changepoints.csv", dtype={"break": str, "first_after": str})
    stress = pd.read_csv(out / "regime_shift_stress_index.csv", parse_dates=["Datetime"])
    label = summary["response_label"]
    st.markdown(f"*What this shows:* whether the {label} and its environment changed state, and when; an index that sums up "
                "how the environment moved; and whether the response showed the signs that often come before a tipping point.")
    response, heat = qlr_breaks(out)
    start = summary.get("year_start_month", 1)             # a run before ADR-0026: calendar years
    metrics = headline_metrics(summary, break_distance(response, heat, start))
    if metrics:
        for c, (name, value) in zip(st.columns(len(metrics)), metrics):
            c.metric(name, value)
    distance = distance_sentence(response, heat, label, start)
    if distance:
        st.markdown(distance)
    st.markdown(summary["verdict"])

    fig = exposure_figure(summary, response, heat)
    if fig is not None:
        theme.show(fig, height=340, title="Heatwave exposure and the response, year by year", key="regime_shift_exposure")
        st.caption("How to read it: bars, heatwave days per complete year (a year without a heatwave is 0); line, the yearly "
                   f"mean of the months with a measurement of the {label}. A dashed line marks a break only when the change-point "
                   "test that allows for autocorrelation finds it significant (heatwaves in dark red, response in blue), at the "
                   "start of the first year or month of the new level. Two breaks close in time do not show that one caused the "
                   "other; and with a fixed climatology a warming sea produces more heatwave days, so a break here can be a trend "
                   "read as a step." + year_sentence(start))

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
        st.markdown("**Where each variable split most**")
        st.write(breaks_sentence(table))
        n = len(summary["annual_environment"])
        theme.show(environment_figure(summary["annual_environment"], start), height=120 + 140 * n,
                   title="Yearly means (years with all 12 months)", key="regime_shift_environment")
        st.caption("How to read it: the yearly mean of each variable, over the years that have all 12 months. The split named "
                   "above is where the values before and after differ most in rank; it describes the series and is not drawn as "
                   "a break, because the test behind it does not allow for one year resembling the next.")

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

    with st.expander("All the rank splits (Pettitt, descriptive)"):
        if summary.get("pettitt_means"):                  # a run before 31/12 does not say it
            st.caption(f"Means: {summary['pettitt_means']}.")
        shown = table.rename(columns={"break": "last value before the split", "first_after": "first value after"})
        st.dataframe(theme.styled(shown, {"mean_before": "{:.3g}", "mean_after": "{:.3g}"}),
                     hide_index=True, use_container_width=True, placeholder=theme.MISSING, column_config=theme.column_help(shown))
        st.download_button("Download (CSV)", table.to_csv(index=False).encode(), "regime_shift_changepoints.csv", "text/csv",
                           key="regime_shift_download")
