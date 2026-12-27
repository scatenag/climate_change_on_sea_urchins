"""The marine heatwaves of the site (the catalogue in the dataset folder, Hobday et al. 2016 against the study's baseline).
Not an analysis: the events every heatwave analysis reads."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ..study_frames import complete_years
from . import theme

SECTION = "Marine heatwaves"
CATEGORIES = ("Moderate", "Strong", "Severe", "Extreme")


def read(out: Path) -> tuple[pd.DataFrame, dict]:
    path = out / "dataset" / "mhw_events.csv"
    if not path.read_text().strip():                       # no event: the builder writes an empty table with no header
        events = pd.DataFrame(columns=["start_date", "end_date", "peak_date", "duration_days", "intensity_max", "intensity_mean",
                                       "category", "year"])
    else:
        events = pd.read_csv(path, parse_dates=["start_date", "end_date", "peak_date"])
    manifest = json.loads((out / "dataset" / "dataset.manifest.json").read_text())
    return events, manifest


def read_daily(out: Path) -> pd.DataFrame | None:
    path = out / "dataset" / "daily.csv"
    return pd.read_csv(path, parse_dates=["Datetime"]) if path.is_file() else None


def daily_figure(daily: pd.DataFrame) -> go.Figure:
    """The daily temperature, its climatology and the threshold, with the heatwave days filled between the threshold and the
    temperature (the usual picture of Hobday et al. 2016)."""
    event_top = daily["Temperature"].where(daily["in_event"].astype(bool), daily["threshold"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["Datetime"], y=daily["climatology"], name="climatology", mode="lines",
                             line=dict(color=theme.OCEAN, width=1, dash="dash")))
    fig.add_trace(go.Scatter(x=daily["Datetime"], y=daily["threshold"], name="threshold (90th percentile)", mode="lines",
                             line=dict(color=theme.HEAT_DARK, width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=daily["Datetime"], y=event_top, name="heatwave", mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(231,111,81,0.55)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=daily["Datetime"], y=daily["Temperature"], name="sea-surface temperature", mode="lines",
                             line=dict(color="#343a40", width=0.8)))
    fig.update_yaxes(title_text="°C")
    last = daily["Datetime"].max()
    fig.update_xaxes(range=[max(daily["Datetime"].min(), last - pd.DateOffset(years=3)), last], rangeslider=dict(visible=True, thickness=0.06))
    return fig


def per_year(annual: pd.DataFrame) -> pd.DataFrame:
    """Events and the largest peak per complete year (`study_frames.complete_years`): 0 events in a quiet year, no peak."""
    return annual[["year", "event_count", "max_intensity"]].rename(columns={"event_count": "events"}).reset_index(drop=True)


def read_annual(out: Path, daily: pd.DataFrame | None) -> pd.DataFrame | None:
    path = out / "dataset" / "mhw_annual.csv"
    if daily is None or not path.read_text().strip():
        return None
    return complete_years(pd.read_csv(path), daily[["Datetime", "Temperature"]])


def days_by_year_and_category(events: pd.DataFrame) -> pd.DataFrame:
    """Heatwave days per year (of the event's start) and category: one row per year, one column per category."""
    if events.empty:
        return pd.DataFrame(columns=list(CATEGORIES))
    t = events.pivot_table(index="year", columns="category", values="duration_days", aggfunc="sum", fill_value=0)
    return t.reindex(columns=[c for c in CATEGORIES if c in t.columns])


def summary(events: pd.DataFrame, baseline: list[int]) -> str:
    if events.empty:
        return f"No marine heatwave was detected against the climatology of {baseline[0]}–{baseline[1]}."
    top = events.loc[events["intensity_max"].idxmax()]
    longest = events.loc[events["duration_days"].idxmax()]
    return (f"{len(events)} marine heatwave{'s' if len(events) != 1 else ''} against the climatology of {baseline[0]}–{baseline[1]}, "
            f"{int(events['duration_days'].sum())} days in all. The most intense peaked at {top['intensity_max']:.1f} °C above the "
            f"threshold on {top['peak_date']:%d %b %Y} ({top['category']}); the longest lasted {int(longest['duration_days'])} days "
            f"from {longest['start_date']:%d %b %Y}.")


def glance(out: Path) -> dict:
    """The first sentence of the heatwaves section: the events found (the dataset, not an analysis: no test)."""
    events, manifest = read(out)
    return {"headline": summary(events, manifest["baseline"]), "passing": None}


def render(out: Path, state) -> None:
    events, manifest = read(out)
    baseline = manifest["baseline"]
    counts = events["category"].value_counts() if not events.empty else pd.Series(dtype=int)
    cols = st.columns(len(CATEGORIES))
    for c, cat in zip(cols, CATEGORIES):
        c.metric(cat, int(counts.get(cat, 0)))
    st.write(summary(events, baseline))
    if events.empty:
        return
    daily = read_daily(out)
    if daily is not None:
        st.markdown("##### The temperature day by day")
        st.caption("A marine heatwave is at least five days in a row above the threshold (the 90th percentile of the same days of "
                   "the baseline years); the red areas are the heatwave days. Drag the bar under the chart to move in time.")
        theme.show(daily_figure(daily), height=380, key="mhw_daily")
    annual = read_annual(out, daily)
    if annual is None or annual.empty:
        return _rest(events)
    yearly = per_year(annual)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Heatwaves per year", "Strongest peak of the year (°C above the threshold)"))
    fig.add_trace(go.Bar(x=yearly["year"], y=yearly["events"], marker_color=theme.HEAT, showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=yearly["year"], y=yearly["max_intensity"], marker_color=theme.HEAT_DARK, showlegend=False), row=1, col=2)
    theme.show(fig, height=280, key="mhw_per_year")
    st.caption(f"Complete years only ({int(yearly['year'].min())}–{int(yearly['year'].max())}); an event is counted in the year it "
               "starts.")
    _rest(events[events["year"].isin(yearly["year"])])


def _rest(events: pd.DataFrame) -> None:
    table = days_by_year_and_category(events)
    fig = go.Figure([go.Bar(x=table.index, y=table[c], name=c, marker_color=theme.CATEGORY_COLORS[c]) for c in table.columns])
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="heatwave days")
    theme.show(fig, height=300, title="Heatwave days per year, by category", key="mhw_days_year")
    fig = go.Figure()
    for cat in CATEGORIES:
        e = events[events["category"] == cat]
        if e.empty:
            continue
        fig.add_trace(go.Scatter(x=e["peak_date"], y=e["intensity_max"], mode="markers", name=cat,
                                 marker=dict(size=(e["duration_days"].clip(upper=120) ** 0.5) * 3 + 4, color=theme.CATEGORY_COLORS[cat],
                                             line=dict(color="white", width=0.5), opacity=0.85),
                                 customdata=e[["duration_days", "start_date"]],
                                 hovertemplate="peak %{x|%d %b %Y}<br>%{y:.2f} °C above the threshold<br>%{customdata[0]} days"))
    fig.update_yaxes(title_text="peak (°C above the threshold)")
    theme.show(fig, height=320, title="Every event: peak intensity (size: duration)", key="mhw_events")
    st.caption("Categories of Hobday et al. (2018): the peak as a multiple of the distance between the threshold and the "
               "climatology (Moderate 1–2×, Strong 2–3×, Severe 3–4×, Extreme ≥4×). If the "
               "sea warms over the record, a fixed baseline makes later years count more heatwave days partly because of that "
               "warming.")
    with st.expander("All events"):
        st.dataframe(events[["start_date", "end_date", "duration_days", "intensity_max", "intensity_mean", "category"]]
                     .sort_values("start_date", ascending=False), hide_index=True, use_container_width=True)
