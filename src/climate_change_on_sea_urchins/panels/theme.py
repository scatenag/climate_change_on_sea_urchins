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
GOOD, BAD, NEUTRAL = "#2a9d8f", "#e63946", "#adb5bd"
VARIABLE_COLORS = {"Temperature": HEAT, "Salinity": "#6a4c93", "O2": OCEAN, "pH": "#f4a261", "CO2": "#495057"}
CATEGORY_COLORS = {"Moderate": "#ffd166", "Strong": "#f4a261", "Severe": "#e76f51", "Extreme": "#9d0208"}


def style(fig: go.Figure, *, height: int = 320, title: str | None = None) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      title=dict(text=title, x=0, font=dict(size=15)) if title else None,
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
