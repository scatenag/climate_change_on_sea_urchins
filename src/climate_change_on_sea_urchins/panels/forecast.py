"""Panel of the projection of the response under declared scenarios (`forecast` in the engine): forecast_summary.json,
forecast_projection.csv, forecast_exogenous.csv, and the measured response of the dataset (`dataset/monthly.csv`).

It mirrors the forecast tab of the dashboard of the case (the trajectory of the response with its interval under each scenario,
up to a year the reader chooses, the variables and the equation, the tables to download), with the method of the engine: the
scenarios are the study's, the intervals the model's (forecast error and parameters), and the skill comes first when the model does no better than the monthly
averages. The "mechanistic" curves of that tab are not here: their shapes are fixed constants of the case, not results."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import theme

SECTION = "Forecast"
REFERENCE_COLORS = {"persistence": theme.NEUTRAL, "trend continuation": theme.DEEP}
DECLARED_COLORS = ("#e76f51", "#6a4c93", "#f4a261", "#2a9d8f", "#0077b6", "#9d0208")


def colors(summary: dict) -> dict[str, str]:
    declared = [s["name"] for s in summary["scenarios"] if s["kind"] == "declared"]
    return {**REFERENCE_COLORS, **{n: DECLARED_COLORS[i % len(DECLARED_COLORS)] for i, n in enumerate(declared)}}


def _fmt(x: float) -> str:
    return f"{x:.3g}"


def summary_sentence(s: dict) -> str:
    """What the projection says, from the values: scenarios, period, training, the range at the end, the most adverse one."""
    label, unit = s["response_label"], s["response_unit"]
    names = [x["name"] for x in s["scenarios"]]
    finals = [x["final"]["mean"] for x in s["scenarios"]]
    t, h = s["training"], s["horizon"]
    worst = "lowest" if s["adverse_direction"] == "decrease" else "highest"
    return (f"A projection of {label} under {len(names)} scenarios ({', '.join(names)}) for {h['years']} years, "
            f"{h['first']} to {h['last']}, from a model fitted on {t['months']} consecutive months ({t['first']} to {t['last']}, "
            f"{t['measured_months']} of them measured). In {h['last']} the projected {label} ranges from {_fmt(min(finals))} to "
            f"{_fmt(max(finals))}{theme.unit_after(unit)} across the scenarios; the {worst}, the most adverse for this response, is under "
            f"\u201c{s['most_adverse_at_the_end']}\u201d.")


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: its sentence; a projection, not a test."""
    return {"headline": summary_sentence(json.loads((out / "forecast_summary.json").read_text())), "passing": None,
            "note": "not counted: a projection under scenarios, not a test"}


def skill_sentence(s: dict) -> tuple[str, bool]:
    """The check of skill in words, and whether it must be read as a warning (no better than the monthly averages)."""
    k, label = s["skill"], s["response_label"]
    if k["skill"] is None:
        return (f"The skill of the model could not be checked: no measured month of {label} in the last "
                f"{len(k['origins']) or 'few'} years had a forecast to compare with.", True)
    years = len(k["origins"])
    if k["skill"] <= 0:
        return (f"Warning: over the last {years} years of the training period, forecasting 12 months ahead with the observed "
                f"variables, the model did no better than the monthly averages of {label} (skill {k['skill']:.2f}, "
                f"{k['months_evaluated']} measured months). Read the projections as an illustration of the scenarios, not as "
                "expected values.", True)
    return (f"Over the last {years} years of the training period, forecasting 12 months ahead with the observed variables, the "
            f"model's mean error was {k['skill']:.0%} smaller than that of the monthly averages of {label} (skill "
            f"{k['skill']:.2f}, {k['months_evaluated']} measured months). The variables were known there, as a projection does "
            "not know them: this is an upper bound of the skill of the projection.", False)


def coefficient_sentences(s: dict) -> list[str]:
    """One sentence per exogenous variable: the change of the response per unit of it, with the interval."""
    by_column = {v["column"]: v for v in s["variables"]}
    out = []
    for c in s["coefficients"]:
        v = by_column[c["variable"]]
        zero = "; the interval includes 0" if c["lower"] <= 0 <= c["upper"] else ""
        out.append(f"{s['response_label']} changes by {_fmt(c['estimate'])} {s['response_unit']} per {v['unit']} of {v['label']} "
                   f"({s['ci_level']:.0%} interval {_fmt(c['lower'])} to {_fmt(c['upper'])}{zero}).")
    return out


def below_zero_sentence(s: dict, projection: pd.DataFrame) -> str | None:
    """Said when an interval goes below 0: the model's interval is shown as it is, not cut."""
    if (projection["lower"] < 0).any():
        return (f"Part of an interval goes below 0, a value {s['response_label']} may not be able to take: the intervals are "
                "shown as the model gives them, not cut.")
    return None


def projection_figure(monthly: pd.DataFrame, projection: pd.DataFrame, s: dict, last_year: int) -> go.Figure:
    """The measured response, then each scenario's projection with its interval, up to `last_year`."""
    fig = go.Figure()
    measured = monthly["response"].where(~monthly["response_imputed"].astype(bool))
    fig.add_trace(go.Scatter(x=monthly["Datetime"], y=measured, mode="lines+markers", name=f"{s['response_label']} (measured)",
                             line=dict(color=theme.RESPONSE, width=1), marker=dict(size=4), connectgaps=False))
    col = colors(s)
    for name in [x["name"] for x in s["scenarios"]]:
        sub = projection[(projection["scenario"] == name) & (projection["Datetime"].dt.year <= last_year)]
        c = col[name]
        fig.add_trace(go.Scatter(x=pd.concat([sub["Datetime"], sub["Datetime"][::-1]]),
                                 y=pd.concat([sub["upper"], sub["lower"][::-1]]), fill="toself", fillcolor=c, opacity=0.12,
                                 line=dict(width=0), hoverinfo="skip", showlegend=False, name=f"{name} interval"))
        fig.add_trace(go.Scatter(x=sub["Datetime"], y=sub["mean"], mode="lines", name=name,
                                 line=dict(color=c, width=2, dash="dot" if name in REFERENCE_COLORS else "solid")))
    end = pd.Timestamp(s["training"]["last"] + "-01")
    fig.add_shape(type="line", x0=end, x1=end, xref="x", y0=0, y1=1, yref="paper", line=dict(dash="dash", color="grey"))
    fig.update_yaxes(title_text=theme.with_unit(s["response_label"], s["response_unit"]))
    return fig


def exogenous_figure(monthly: pd.DataFrame, exog: pd.DataFrame, s: dict, variable: dict) -> go.Figure:
    """One variable: its observed months, then its path under each scenario."""
    fig = go.Figure()
    c = variable["column"]
    fig.add_trace(go.Scatter(x=monthly["Datetime"], y=monthly[c], mode="lines", name="observed",
                             line=dict(color=theme.color_of(c), width=1)))
    col = colors(s)
    for name in [x["name"] for x in s["scenarios"]]:
        sub = exog[exog["scenario"] == name]
        fig.add_trace(go.Scatter(x=sub["Datetime"], y=sub[c], mode="lines", name=name,
                                 line=dict(color=col[name], width=1.5, dash="dot" if name in REFERENCE_COLORS else "solid")))
    fig.update_yaxes(title_text=f"{variable['label']} ({variable['unit']})")
    return fig


def scenario_table(s: dict) -> pd.DataFrame:
    by_column = {v["column"]: v for v in s["variables"]}
    rows = []
    for x in s["scenarios"]:
        row = {"scenario": x["name"], "kind": x["kind"], "source": x["source"]}
        for c, rate in x["per_decade"].items():
            row[f"{by_column[c]['label']} per decade ({by_column[c]['unit']})"] = rate
        row[f"{s['response_label']} in {s['horizon']['last']}"] = x["final"]["mean"]
        row["interval"] = f"{_fmt(x['final']['lower'])} to {_fmt(x['final']['upper'])}"
        rows.append(row)
    return pd.DataFrame(rows)


def render(out: Path, state: dict) -> None:
    s = json.loads((out / "forecast_summary.json").read_text())
    projection = pd.read_csv(out / "forecast_projection.csv", parse_dates=["Datetime"])
    exog = pd.read_csv(out / "forecast_exogenous.csv", parse_dates=["Datetime"])
    monthly = pd.read_csv(out / "dataset" / "monthly.csv", parse_dates=["Datetime"])
    label = s["response_label"]
    st.write(f"What could {label} do in the next {s['horizon']['years']} years if the environment followed each scenario? "
             "A projection conditional on the scenarios, not a prediction.")
    text, warn = skill_sentence(s)
    (st.warning if warn else st.info)(text)
    st.write(summary_sentence(s))
    first, last = int(projection["Datetime"].dt.year.min()), int(projection["Datetime"].dt.year.max())
    year = st.slider("Last year shown", min_value=first, max_value=last, value=last, key="forecast_last_year") if last > first else last
    theme.show(projection_figure(monthly, projection, s, year), height=460, key="forecast_projection",
               title=f"{label}: measured, then projected under each scenario")
    st.caption(f"Each line is the model's projection under one scenario, with its {s['ci_level']:.0%} interval (shaded); the "
               "dashed vertical line is the end of the training period. Dotted lines are the two references the engine always "
               "adds: persistence (the recent monthly climatology of each variable, unchanged) and trend continuation (the linear "
               "trend fitted on the training period, continued). The intervals add the uncertainty of the model's coefficients "
               f"({s['intervals']['parameters']['draws']} draws, seed {s['intervals']['parameters']['seed']}) to its forecast "
               "error: they do not include the uncertainty of the scenarios themselves.")
    if (note := below_zero_sentence(s, projection)):
        st.caption(note)
    st.markdown("**The variables under each scenario**")
    for v in s["variables"]:
        theme.show(exogenous_figure(monthly, exog, s, v), height=300, key=f"forecast_exog_{v['column']}", title=v["label"])
    st.caption(f"Every scenario starts from the monthly climatology of {s['climatology']['first']} to "
               f"{s['climatology']['last']}, the level of the middle of that period ({s['climatology']['centre_month']}), and "
               "changes from there by its rate per decade.")
    for sentence in coefficient_sentences(s):
        st.write(sentence)
    with st.expander("Variables and equation"):
        st.markdown(f"The {label} of month *t* is regressed on the declared variables of the same month and on two annual "
                    "harmonics of the calendar month (the seasonal cycle), with errors that carry over from one month to the next "
                    "(AR(1)); the model is fitted on the measured months only (the months without a measurement are skipped, not "
                    "filled). Each variable enters standardised on the training period; the coefficients are shown in its units.")
        st.latex(r"y_t = c + \sum_j \beta_j x_{j,t} + \sum_{k=1}^{2}\Big[a_k \sin\tfrac{2\pi k m_t}{12} + b_k \cos\tfrac{2\pi k m_t}{12}\Big]"
                 r" + \eta_t,\qquad \eta_t = \phi\,\eta_{t-1} + \varepsilon_t")
        st.markdown("Scenario *s* sets each variable to its recent monthly climatology plus its rate per decade times the years "
                    f"since {s['climatology']['centre_month']}, the middle of the climatology's period.")
    with st.expander("Tables"):
        table = scenario_table(s)
        st.dataframe(table, hide_index=True, use_container_width=True, column_config=theme.column_help(table))
        st.download_button("Scenarios (CSV)", table.to_csv(index=False), file_name="forecast_scenarios.csv", mime="text/csv",
                           key="forecast_dl_scenarios", on_click="ignore")
        st.download_button("Projections (CSV)", projection.to_csv(index=False), file_name="forecast_projection.csv",
                           mime="text/csv", key="forecast_dl_projection", on_click="ignore")
        st.download_button("Variables under the scenarios (CSV)", exog.to_csv(index=False), file_name="forecast_exogenous.csv",
                           mime="text/csv", key="forecast_dl_exogenous", on_click="ignore")
    st.caption("Limits: the projection assumes that the relation estimated on the training period stays the same outside the "
               "values observed, and that the response follows the variables of the same month only. It is conditional on the "
               "scenarios, which the study declares; it is not a prediction of what will happen.")
