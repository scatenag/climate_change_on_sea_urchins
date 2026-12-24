"""The data the study is analysed on: the response, month by month, and the environmental variables (the dataset folder that
`ccsu-run-study` writes). Not an analysis: what every analysis starts from."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from . import theme

SECTION = "Data"


def read(out: Path) -> tuple[pd.DataFrame, dict, dict]:
    monthly = pd.read_csv(out / "dataset" / "monthly.csv", parse_dates=["Datetime"])
    manifest = json.loads((out / "dataset" / "dataset.manifest.json").read_text())
    run = json.loads((out / "run.json").read_text())
    return monthly, manifest, run


def variables_of(monthly: pd.DataFrame) -> list[str]:
    return [c for c in monthly.columns if c not in ("Datetime",) and not c.startswith("response")]


def response_figure(monthly: pd.DataFrame, label: str, unit: str) -> go.Figure:
    real = monthly[~monthly["response_imputed"].astype(bool) & monthly["response"].notna()]
    filled = monthly[monthly["response_imputed"].astype(bool) & monthly["response"].notna()]
    fig = go.Figure()
    has_ci = real["response_ci_upper"].notna().any() and real["response_ci_lower"].notna().any()
    error = dict(type="data", symmetric=False, array=(real["response_ci_upper"] - real["response"]).to_numpy(),
                 arrayminus=(real["response"] - real["response_ci_lower"]).to_numpy(), color="#b7d7d3", thickness=1) if has_ci else None
    fig.add_trace(go.Scatter(x=real["Datetime"], y=real["response"], mode="lines+markers", name="measured",
                             line=dict(color=theme.RESPONSE, width=1.5), marker=dict(size=6), error_y=error,
                             connectgaps=False))
    if not filled.empty:
        fig.add_trace(go.Scatter(x=filled["Datetime"], y=filled["response"], mode="markers", name="filled (declared imputation)",
                                 marker=dict(size=6, color="white", line=dict(color=theme.IMPUTED, width=1.5))))
    fig.update_yaxes(title_text=f"{label} ({unit})")
    return fig


def variables_figure(monthly: pd.DataFrame, variables: list[str]) -> go.Figure:
    fig = make_subplots(rows=len(variables), cols=1, shared_xaxes=True, vertical_spacing=0.04, subplot_titles=variables)
    for i, v in enumerate(variables, start=1):
        fig.add_trace(go.Scatter(x=monthly["Datetime"], y=monthly[v], mode="lines", name=v, showlegend=False,
                                 line=dict(color=theme.color_of(v), width=1.4)), row=i, col=1)
    return fig


def render(out: Path, state) -> None:
    monthly, manifest, run = read(out)
    p = run["parameters"]
    label, unit = p["response_label"], p["response_unit"]
    cov = manifest["coverage"]
    variables = variables_of(monthly)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Months with a measurement", cov["response"]["months_with_value"])
    c2.metric("Period of the response", f"{cov['response']['first']} → {cov['response']['last']}")
    c3.metric("Marine heatwaves", cov["mhw"]["events"])
    c4.metric("Environmental variables", len(variables))
    st.markdown(f"##### {label}")
    filled = cov["response"]["months_imputed"]
    st.caption(f"Monthly values of the response ({unit}); bars: the interval the data give. "
               + (f"{filled} month(s) were filled as the study declares (hollow points): the tests use measured months only."
                  if filled else "No month is filled: a month without a measurement stays empty."))
    theme.show(response_figure(monthly, label, unit), height=300, key="data_response")
    st.markdown("##### Environment at the site")
    st.caption("Monthly means at the grid cells around the site (Copernicus Marine). The temperature is the mean of the daily "
               "sea-surface temperature; a month with a missing day is left empty.")
    theme.show(variables_figure(monthly, variables), height=150 + 130 * len(variables), key="data_variables")
    st.download_button("Download the monthly table (CSV)", monthly.to_csv(index=False).encode(), "monthly.csv", "text/csv",
                       key="data_download")
