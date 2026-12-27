"""One look for every chart of the results page: the colours of the app's theme (.streamlit/config.toml), a clean background,
readable fonts, and the same colour for the same thing in every panel (the response, the temperature, the heatwaves)."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

OCEAN = "#0077b6"          # the app's primary colour
DEEP = "#023e8a"
SEA = "#48cae4"
RESPONSE = "#2a9d8f"       # the response series, everywhere
IMPUTED = "#9aa5b1"        # a filled (not measured) value
HEAT = "#e76f51"           # warm: temperature and heatwaves
HEAT_DARK = "#9d0208"
OCEAN_LIGHT = "#90c2e7"    # the app colour with less weight: a lag that passes but carries a reading mark (step 3)
HEAT_LIGHT = "#f4a582"     # a heat mark with less weight: a lag that passes but is marked as a probable echo
GOOD, BAD, NEUTRAL = "#2a9d8f", "#e63946", "#adb5bd"
VARIABLE_COLORS = {"Temperature": HEAT, "Salinity": "#6a4c93", "O2": OCEAN, "pH": "#f4a261", "CO2": "#495057"}
CATEGORY_COLORS = {"Moderate": "#ffd166", "Strong": "#f4a261", "Severe": "#e76f51", "Extreme": "#9d0208"}


def style(fig: go.Figure, *, height: int = 320, title: str | None = None) -> go.Figure:
    if title:
        fig.update_layout(title=dict(text=title, x=0, font=dict(size=15)))
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=60 if title else 40, b=10),
                      font=dict(family="Source Sans Pro, sans-serif", size=13, color="#212529"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#e9ecef")
    return fig


def show(fig: go.Figure, *, height: int = 320, title: str | None = None, key: str | None = None) -> None:
    st.plotly_chart(style(fig, height=height, title=title), use_container_width=True, key=key,
                    config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}})


def color_of(variable: str) -> str:
    return VARIABLE_COLORS.get(variable, DEEP)


# --- names and units of the series (the monthly heatwave metrics, the catalogue's unit strings) --------------------------
SERIES_NAMES = {"mhw_peak_intensity": "Heatwave peak intensity", "mhw_days": "Heatwave days", "mhw_cum_intensity": "Heatwave cumulative intensity"}
UNIT_TEXT = {"degC": "°C", "1": "", "0.001": "PSU", "mmol m-3": "mmol/m³"}


def series_name(column: str, response_label: str) -> str:
    """What a reader is shown for a column of the engine's files: the study's label for the response, a plain name for the
    heatwave metrics, the catalogue's column name for a variable."""
    if column == "response":
        return response_label
    if column == "response_trials":
        return f"{response_label} (individual determinations)"
    return SERIES_NAMES.get(column, column)


def unit_text(unit: str | None) -> str:
    return UNIT_TEXT.get(unit, unit or "") if unit is not None else ""


def fmt_p(p) -> str:
    """A p value as a reader sees it: '= 0.0123' (3 significant digits) or '< 0.001', 'not computed' when there is none."""
    if p is None or p != p:
        return "not computed"
    return "< 0.001" if p < 0.001 else f"= {p:.3g}"


# --- the chrome of the app (landing page, progress, the chart of step 3): darker shades for text and for what did not pass ----
RESPONSE_DARK = "#1f7a70"  # the response's colour for text on white (contrast)
MUTED = "#868e96"          # a bar or mark that did not pass a test
