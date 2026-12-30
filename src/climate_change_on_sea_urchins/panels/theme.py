"""One look for every chart of the results page: the colours of the app's theme (.streamlit/config.toml), a clean background,
readable fonts, and the same colour for the same thing in every panel (the response, the temperature, the heatwaves).

Two keys that do not share a hue. Whether a test passes its correction is said by one key in the panels that mark a lag (step 3,
the heatwave lags, the robustness checks, the superposed epochs; `key_caption`): dark green with ★ when it passes, light green with
≈ when it passes but is marked as a probable echo of a stronger lag (? when that could not be checked), light grey when it does
not pass. A direction (a positive or negative r, a value that goes up or down) is said by one diverging scale, `DIVERGING`, blue
for lower and red for higher, and by its two ends (`LOWER`, `HIGHER`) where a bar has a direction; green is in neither. Other
colours name things (the response, the temperature, the heatwave categories); the thermal-legacy panel keeps a key of its own,
stated in its caption. The marks of the three states differ by 1.5:1 or more from each other and keep 3:1 against the page
(the light ones with an outline), the captions 4.5:1 (WCAG 2.1, tests/test_ux_charts.py)."""
from __future__ import annotations

import re
import textwrap

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pandas.io.formats.style import Styler
from plotly.colors import get_colorscale
from plotly.subplots import make_subplots

from .. import catalog, glossary
from ..study_frames import MHW_METRIC_NAMES

BACKGROUND = "#f8f9fa"     # the page (backgroundColor of .streamlit/config.toml)
CAPTION = "#5c636a"        # the text of the captions (chrome.CSS): 4.5:1 or more against BACKGROUND
OCEAN = "#0077b6"          # the app's primary colour
DEEP = "#023e8a"
SEA = "#2196b5"
RESPONSE = "#2a9d8f"       # the response series, everywhere
IMPUTED = "#7d8895"        # a filled (not measured) value
HEAT = "#e76f51"           # warm: temperature and heatwaves
HEAT_DARK = "#9d0208"
GOOD, BAD, NEUTRAL = "#2a9d8f", "#e63946", "#adb5bd"
VARIABLE_COLORS = {"response": RESPONSE, "Temperature": HEAT, "Salinity": "#6a4c93", "O2": OCEAN, "pH": "#f4a261", "CO2": "#495057"}
CATEGORY_COLORS = {"Moderate": "#ffd166", "Strong": "#f4a261", "Severe": "#e76f51", "Extreme": "#9d0208"}
DIVERGING = "RdBu_r"       # the one scale of a direction: blue = lower or negative, red = higher or positive
LOWER, HIGHER = get_colorscale(DIVERGING)[0][1], get_colorscale(DIVERGING)[-1][1]   # its two ends, for a bar with a direction
DESCRIPTIVE = "#343a40"    # a descriptive line drawn with a test (not part of either key)
TITLE_WIDTH = 50           # characters per line of a chart's title: it wraps instead of being cut on a narrow screen


def style(fig: go.Figure, *, height: int = 320, title: str | None = None) -> go.Figure:
    """The look of every chart. The legend goes under the plot, across, at the bottom of the figure: nothing drawn above the plot
    (a title, a subplot title, an annotation) can sit on it. A long title wraps."""
    lines = textwrap.wrap(title, TITLE_WIDTH) if title else []
    if lines:
        fig.update_layout(title=dict(text="<br>".join(lines), x=0, xanchor="left", font=dict(size=15)))
    fig.update_layout(template="plotly_white", height=height + 20 * max(len(lines) - 1, 0),
                      margin=dict(l=10, r=10, t=40 + 20 * len(lines), b=10),
                      font=dict(family="Source Sans Pro, sans-serif", size=13, color="#212529"),
                      legend=dict(orientation="h", yref="container", yanchor="bottom", y=0, x=0, xanchor="left"),
                      hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#e9ecef")
    return fig


def show(fig: go.Figure, *, height: int = 320, title: str | None = None, key: str | None = None) -> None:
    st.plotly_chart(style(fig, height=height, title=title), use_container_width=True, key=key,
                    config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}})


def color_of(variable: str) -> str:
    return VARIABLE_COLORS.get(variable, DEEP)


# --- names and units of the series (the monthly heatwave metrics, the catalogue's unit strings) --------------------------
SERIES_NAMES = MHW_METRIC_NAMES
UNIT_TEXT = {"degC": "°C", "1": "", "0.001": "PSU", "mmol m-3": "mmol/m³"}
FEATURE_NAMES = {"mhw_peak": "peak intensity", "mhw_days": "heatwave days"}            # the lagged features of the random forest
OTHER_FEATURES = {"time_index": "time (years since the first month)", "month_sin": "season (sine of the month)",
                  "month_cos": "season (cosine of the month)"}
_LAGGED = re.compile(r"(mhw_peak|mhw_days)_lag(\d+)")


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


_SST = unit_text(catalog.get("sst_daily").unit_analysis)   # the heatwaves' unit
SERIES_UNITS = {"mhw_peak_intensity": _SST, "mhw_days": "days", "mhw_cum_intensity": f"{_SST}·days"}  # what dataset_builder computes
FEATURE_UNITS = {"mhw_peak": SERIES_UNITS["mhw_peak_intensity"], "mhw_days": SERIES_UNITS["mhw_days"]}


def unit_after(unit: str | None) -> str:
    """' µg/L' after a number, '' for a dimensionless value."""
    shown = unit_text(unit)
    return f" {shown}" if shown else ""


def column_unit(column: str, response_unit: str | None = None) -> str:
    """The unit of a column of the engine's files, as a reader sees it: the study's for the response, the catalogue's for a
    variable, the dataset's for a heatwave metric; "" for none (a dimensionless value)."""
    if column.startswith("response"):
        return unit_text(response_unit)
    if column in SERIES_UNITS:
        return SERIES_UNITS[column]
    units = {v.column: v.unit_analysis for v in catalog.CATALOG.values()}
    return unit_text(units.get(column))


def with_unit(name: str, unit: str | None) -> str:
    """'name (unit)', or the name alone for a dimensionless value ('1' in a study or the catalogue)."""
    shown = unit_text(unit)
    return f"{name} ({shown})" if shown else name


def feature_name(feature: str) -> str:
    """A feature of the random forest in words: 'peak intensity, 3 months before (°C)', 'season (sine of the month)'."""
    m = _LAGGED.fullmatch(feature)
    if m is None:
        return OTHER_FEATURES.get(feature, feature)
    kind, lag = m.group(1), int(m.group(2))
    when = "the same month" if lag == 0 else f"{lag} month{'s' if lag != 1 else ''} before"
    return with_unit(f"{FEATURE_NAMES[kind]}, {when}", FEATURE_UNITS[kind])


# --- p values and tables ----------------------------------------------------------------------------------------------
_P_COLUMN = re.compile(r"(?i)(^p$|^p[_ ]|[_ ]p$|[_ ]p[_ ])")


def p_text(p) -> str:
    """A p value as a table shows it: '< 0.001', otherwise 3 significant digits; '—' when there is none."""
    if isinstance(p, str):
        return p
    if p is None or pd.isna(p):
        return "—"
    p = float(p)
    return "< 0.001" if p < 0.001 else f"{p:.3g}"


def fmt_p(p) -> str:
    """A p value in a sentence: '= 0.0123' (3 significant digits) or '< 0.001', 'not computed' when there is none."""
    if p is None or pd.isna(p):
        return "not computed"
    return "< 0.001" if p < 0.001 else f"= {p:.3g}"


def is_p_column(name) -> bool:
    """Whether a column of a table holds p values, from its name ('p', 'p_value', 'p_bh', 'ADF p', 'partial_p', 'p corrected')."""
    return isinstance(name, str) and bool(_P_COLUMN.search(name))


def number_text(v) -> str:
    """Another number of a table: up to 4 decimals (3 significant digits below 0.001), '—' when there is none."""
    if v is None or pd.isna(v):
        return "—"
    if not isinstance(v, float):
        return str(v)
    return f"{v:.3g}" if v != 0 and abs(v) < 0.001 else f"{v:.4f}".rstrip("0").rstrip(".")


MISSING = "—"   # what a missing cell shows: st.dataframe's `placeholder`, since the browser draws a missing cell with it ("None"
                # without one) whatever the Styler says


def styled(frame: pd.DataFrame, formats: dict | None = None, *, p_missing: str = MISSING):
    """The table as a reader sees it: every p column shown through `p_text` ('< 0.001', 3 significant digits; `p_missing` when
    there is none), the other numbers through `number_text` or the `formats` given. Only the display changes: the columns stay
    numbers, so they sort as numbers, and the files and downloads keep the values."""
    formats, floats = formats or {}, set(frame.select_dtypes("float").columns)
    view = frame.style.format(na_rep="—")
    for c in frame.columns:                 # one column at a time: a format without `subset` resets the columns it does not name
        if is_p_column(c):
            view = view.format(lambda v: p_missing if v is None or pd.isna(v) else p_text(v), subset=[c])
        elif c in formats:
            view = view.format(formats[c], subset=[c], na_rep="—")
        elif c in floats:
            view = view.format(number_text, subset=[c])
    return view


def column_help(frame, terms: dict | None = None) -> dict:
    """The tooltip of each column of a table (a frame or its Styler) that a word of the glossary explains: its definition. `terms`:
    the glossary's word of a short label of this table only (`glossary.LABEL_TERMS` holds the labels with one meaning)."""
    columns = frame.data.columns if isinstance(frame, Styler) else frame.columns
    words = lambda c: glossary.definition(terms[c]) if c in (terms or {}) else glossary.help_for(c)
    return {c: st.column_config.Column(help=h) for c in columns if (h := words(c))}


def dataframe(frame: pd.DataFrame, terms: dict | None = None, **kwargs) -> None:
    """A table of a panel, with its p values readable and the glossary's definitions on the headers of the columns it explains
    (`terms`: as for `column_help`; a `column_config` given wins)."""
    kwargs["column_config"] = column_help(frame, terms) | (kwargs.get("column_config") or {})
    st.dataframe(styled(frame), hide_index=True, use_container_width=True, placeholder=MISSING, **kwargs)


# --- the key of the marks: one meaning per colour ---------------------------------------------------------------------
RESPONSE_DARK = "#1f7a70"  # the response's colour for text on white (contrast)
PASS = "#1b6e2e"           # passes the correction: a hue in neither end of DIVERGING nor among the series' colours
PASS_LIGHT = "#66b874"     # passes, with a reading mark (≈ or ?): the same hue, lighter, outlined in PASS
NOT_PASS = "#ced4da"       # does not pass: light grey, outlined in NOT_PASS_LINE
NOT_PASS_LINE = "#6c757d"
OUTLINE = {PASS: PASS, PASS_LIGHT: PASS, NOT_PASS: NOT_PASS_LINE}
STAR, ECHO, UNCHECKED = "★", "≈", "?"


def state_marker(colors) -> dict:
    """The marker of bars or points coloured by the key: each with the outline of its state, so a light one keeps 3:1."""
    colors = list(colors)
    return dict(color=colors, line=dict(color=[OUTLINE.get(c, c) for c in colors], width=1.5))


def key_caption(*, echoes: bool = True) -> str:
    """The key of the colours and marks, the same in every panel that marks a test."""
    text = f"{STAR} dark green: passes the correction"
    if echoes:
        text += (f"; {ECHO} light green: passes, but probably an echo of a stronger lag; {UNCHECKED} light green: passes, whether "
                 "it is an echo could not be checked")
    return text + "; light grey: does not pass."


def adverse_caption(label: str, direction: str | None, *, where: str = "") -> str:
    """Which colour of `DIVERGING` goes toward the adverse direction the study declared ('' when it declared none)."""
    if direction not in ("decrease", "increase"):
        return ""
    worse, colour = ("lower", "blue") if direction == "decrease" else ("higher", "red")
    return f"For this study a {worse} {label} is worse: {where}{colour} cells go toward the adverse direction."


# --- small multiples: one series per row, each on its own scale --------------------------------------------------------
def small_multiples(series: list[pd.Series], titles: list[str]) -> go.Figure:
    """One panel per series (indexed by date, named after its column), sharing the time axis, each y axis scaled to its own
    values (a pH of 8.05 to 8.10 is not drawn against 0); `titles` names each panel with its unit; the colour of a series is the
    one it has in the results."""
    fig = make_subplots(rows=len(series), cols=1, shared_xaxes=True, vertical_spacing=min(0.08, 0.3 / max(len(series), 1)),
                        subplot_titles=titles)
    for i, (s, title) in enumerate(zip(series, titles), start=1):
        fig.add_trace(go.Scatter(x=s.index, y=s.to_numpy(), mode="lines", name=title, showlegend=False,
                                 line=dict(color=color_of(str(s.name)), width=1.2)), row=i, col=1)
    fig.update_yaxes(autorange=True, rangemode="normal")
    return fig
