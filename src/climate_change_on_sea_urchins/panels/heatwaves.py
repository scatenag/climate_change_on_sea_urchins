"""The marine heatwaves of the site (the catalogue in the dataset folder, Hobday et al. 2016 against the study's baseline).
Not an analysis: the events every heatwave analysis reads."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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
            f"climatology on {top['peak_date']:%d %b %Y} ({top['category']}); the longest lasted {int(longest['duration_days'])} days "
            f"from {longest['start_date']:%d %b %Y}.")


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
                                 hovertemplate="peak %{x|%d %b %Y}<br>%{y:.2f} °C above the climatology<br>%{customdata[0]} days"))
    fig.update_yaxes(title_text="peak intensity (°C)")
    theme.show(fig, height=320, title="Every event: peak intensity (size: duration)", key="mhw_events")
    st.caption("Categories of Hobday et al. (2018): the peak as a multiple of the distance between the threshold and the "
               "climatology (Moderate 1–2×, Strong 2–3×, Severe 3–4×, Extreme ≥4×). With a fixed baseline and a warming sea, later "
               "years count more heatwave days partly because of the trend.")
    with st.expander("All events"):
        st.dataframe(events[["start_date", "end_date", "duration_days", "intensity_max", "intensity_mean", "category"]]
                     .sort_values("start_date", ascending=False), hide_index=True, use_container_width=True)
