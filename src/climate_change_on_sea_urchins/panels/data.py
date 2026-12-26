"""The data the study is analysed on: the response, month by month, and the environmental variables (the dataset folder that
`ccsu-run-study` writes). Not an analysis: what every analysis starts from."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from .. import analyses, catalog
from . import theme

SECTION = "Data"


def read(out: Path) -> tuple[pd.DataFrame, dict, dict]:
    monthly = pd.read_csv(out / "dataset" / "monthly.csv", parse_dates=["Datetime"])
    manifest = json.loads((out / "dataset" / "dataset.manifest.json").read_text())
    run = json.loads((out / "run.json").read_text())
    return monthly, manifest, run


def variables_of(monthly: pd.DataFrame) -> list[str]:
    """The environmental columns the analyses read (the same rule as study_frames: a column no analysis reads is left out)."""
    unread = {catalog.get(i).column for i in analyses.IN_DATASET_ONLY}
    return [c for c in monthly.columns if c != "Datetime" and not c.startswith("response") and c not in unread]


def response_figure(monthly: pd.DataFrame, label: str, unit: str) -> go.Figure:
    real = monthly[~monthly["response_imputed"].astype(bool) & monthly["response"].notna()]
    filled = monthly[monthly["response_imputed"].astype(bool) & monthly["response"].notna()]
    fig = go.Figure()
    has_ci = real["response_ci_upper"].notna().any() and real["response_ci_lower"].notna().any()
    error = dict(type="data", symmetric=False, array=(real["response_ci_upper"] - real["response"]).to_numpy(),
                 arrayminus=(real["response"] - real["response_ci_lower"]).to_numpy(), color="#b7d7d3", thickness=1) if has_ci else None
    measured = monthly["response"].where(~monthly["response_imputed"].astype(bool))       # on every month: a gap breaks the line
    fig.add_trace(go.Scatter(x=monthly["Datetime"], y=measured, mode="lines", line=dict(color=theme.RESPONSE, width=1),
                             opacity=0.5, showlegend=False, hoverinfo="skip", connectgaps=False))
    fig.add_trace(go.Scatter(x=real["Datetime"], y=real["response"], mode="markers", name="measured",
                             marker=dict(size=6, color=theme.RESPONSE), error_y=error))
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


def provenance(run: dict) -> pd.DataFrame:
    """Where every environmental series comes from: the download manifests the run recorded (none for a file given by hand)."""
    manifests = [run.get("download_manifest")] + list((run.get("variable_manifests") or {}).values())
    rows = []
    for m in manifests:
        if not m:
            continue
        d, period = m.get("dataset") or {}, (m.get("period") or {}).get("obtained") or {}      # a partial record shows what it has
        depth, product = d.get("depth_m"), m.get("product")
        row = {"series": m.get("catalog_id", m.get("kind", "—"))}
        if product:                       # recorded since ADR-0026: which product, Mediterranean or global, and its grid
            row.update({"product": product.get("id", "—"), "resolution": product.get("resolution", "—")})
            if "kind" in product:         # model or satellite, and what the value is (recorded since the review of ADR-0026)
                row.update({"kind": product["kind"], "what the value is": product.get("description", "—")})
        row.update({"dataset (Copernicus Marine)": d.get("id", "—"), "version": d.get("version", "—"), "variable": d.get("variable", "—"),
                    "depth (m)": ("surface" if depth[0] is None else f"{depth[0]:g}–{depth[1]:g}") if depth else "—",
                    "from": period.get("start", "—"), "to": period.get("end", "—")})
        rows.append(row)
    return pd.DataFrame(rows)


def grid_words(run: dict) -> str:
    """The grid of each downloaded series as its manifest records it (cell size, box half-width), for the texts that say what the
    site's values are: from the data, never written by hand."""
    manifests = [run.get("download_manifest")] + list((run.get("variable_manifests") or {}).values())
    parts = []
    for m in manifests:
        product = (m or {}).get("product") or {}
        if not product.get("resolution"):
            continue
        h = m.get("box_half_width_deg", (m.get("site") or {}).get("bbox_delta"))
        parts.append(f"{m.get('catalog_id', m.get('kind', 'series'))}: cells of {product['resolution']}"
                     + ("" if h is None else f", box ±{h:.3f}°"))
    return "; ".join(parts) if parts else "the grid is not recorded for these series"


def site_figure(lat: float, lon: float, name: str, half_width: float | None) -> go.Figure:
    fig = go.Figure()
    if half_width:
        la, lo = [lat - half_width, lat - half_width, lat + half_width, lat + half_width, lat - half_width], \
                 [lon - half_width, lon + half_width, lon + half_width, lon - half_width, lon - half_width]
        fig.add_trace(go.Scattermap(lat=la, lon=lo, mode="lines", fill="toself", fillcolor="rgba(0,119,182,0.15)",
                                    line=dict(color=theme.OCEAN, width=1), name="cells averaged", hoverinfo="skip"))
    fig.add_trace(go.Scattermap(lat=[lat], lon=[lon], mode="markers", marker=dict(size=13, color=theme.HEAT), name=name,
                                hovertemplate=f"{lat:.3f}°, {lon:.3f}°<extra></extra>"))
    fig.update_layout(map=dict(style="open-street-map", center=dict(lat=lat, lon=lon), zoom=7), showlegend=False)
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
    has_ci = monthly["response_ci_upper"].notna().any()
    st.caption(f"Monthly values of the response ({unit})" + ("; bars: the interval the data give. " if has_ci else ". ")
               + (f"{filled} month(s) were filled as the study declares (hollow points): the tests use measured months only."
                  if filled else "No month is filled: a month without a measurement stays empty."))
    theme.show(response_figure(monthly, label, unit), height=300, key="data_response")
    st.markdown("##### Environment at the site")
    st.caption("Monthly means at the grid cells around the site. The temperature is the mean of the daily "
               "sea-surface temperature; a month with a missing day is left empty.")
    theme.show(variables_figure(monthly, variables), height=150 + 130 * len(variables), key="data_variables")
    site = run.get("site")
    if site:
        manifest_site = (run.get("download_manifest") or {}).get("site") or {}
        left, right = st.columns([1, 1])
        with left:
            st.markdown("##### The site")
            half = (run.get("download_manifest") or {}).get("box_half_width_deg", manifest_site.get("bbox_delta"))
            theme.show(site_figure(site["lat"], site["lon"], site["name"], half), height=300,
                       key="data_site")
        with right:
            st.markdown("##### Where the data come from")
            table = provenance(run)
            if table.empty:
                st.caption("No download record: the environmental series were given as files.")
            else:
                st.dataframe(table, hide_index=True, use_container_width=True)
                st.caption(f"Monthly and daily means over the sea cells of the box around the site ({grid_words(run)}). Near "
                           "an island, a lagoon or a strait the grid cell may not represent the water your organisms live in.")
    st.download_button("Download the monthly table (CSV)", monthly.to_csv(index=False).encode(), "monthly.csv", "text/csv",
                       key="data_download")
