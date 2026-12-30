"""Panel of the before/after contrast of the engine: `period_tests.json`, `period_means.csv`, `period_distributions.csv`."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import glossary
from . import theme

SECTION = "Before / after"
KEY = "period_split"
SIDE_COLORS = {"before": theme.SEA, "after": theme.HEAT}


def read(out: Path):
    tests = json.loads((out / "period_tests.json").read_text())
    means = pd.read_csv(out / "period_means.csv")
    dist = pd.read_csv(out / "period_distributions.csv", parse_dates=["Datetime"])
    return tests, means, dist


def contrast_sentence(name: str, e: dict, unit: str, *, response: bool, adverse_direction: str | None) -> str:
    """One series: the means before and after, the change in %, toward the adverse direction for the response, and the
    Mann-Whitney p, all from the values; or why it was not compared."""
    if not e["tested"]:
        return f"{name}: not compared ({e['reason']})."
    u = f" {unit}" if unit else ""
    change = ""
    if e.get("change_pct") is not None:
        change = f" ({e['change_pct']:+.1f}%"
        if response and e.get("change_toward_adverse_pct") is not None:
            worse = round(e["change_toward_adverse_pct"], 1)
            if worse == 0:
                change += f", no change in the adverse direction (the study says a {adverse_direction} is adverse)"
            else:
                word = "toward" if worse > 0 else "away from"
                change += f", {abs(worse):.1f}% {word} the adverse direction: the study says a {adverse_direction} is adverse"
        change += ")"
    bh = f" (after Benjamini-Hochberg p {theme.fmt_p(e['p_bh'])})" if "p_bh" in e else ""
    seasons = (" The two sides do not cover the same months of the year: the means mix different seasons."
               if e.get("mixes_seasons") else "")
    caveat = f" Note: {e['caveat']}." if e.get("caveat") else ""
    return (f"{name}: mean {e['mean_pre']:.3g} → {e['mean_post']:.3g}{u}{change}, median {e['median_pre']:.3g} → "
            f"{e['median_post']:.3g}; {e['n_pre']} values before ({e['label_pre']}), {e['n_post']} after ({e['label_post']}); "
            f"Mann-Whitney p {theme.fmt_p(e['mannwhitney_p'])}{bh}.{seasons}{caveat}")


def contrast_counts(tests: dict) -> tuple[int, int]:
    """(series that differ after Benjamini-Hochberg, series compared): what the overview and the card count."""
    done = [e for e in tests["series"].values() if e["tested"]]
    return sum(1 for e in done if e["p_bh"] < tests["alpha"]), len(done)


def overview(tests: dict) -> str:
    """How many series were compared and how many differ after the Benjamini-Hochberg correction the file declares."""
    low, done = contrast_counts(tests)
    return (f"Split date {tests['split_date']}: {done} of {len(tests['series'])} series compared, {low} with a Mann-Whitney "
            f"p below {tests['alpha']:g} after Benjamini-Hochberg over the series. Descriptive, not a proof: {tests['basis_text']}; "
            "consecutive months are not independent draws.")


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: the overview with its caveat, and the series that differ before and
    after (`contrast_counts`); descriptive, as the overview says."""
    tests = json.loads((out / "period_tests.json").read_text())
    low, done = contrast_counts(tests)
    return {"headline": overview(tests), "passing": low, "of": done, "label": "series that differ before and after",
            "corrected": True, "note": "descriptive, not a proof"}


def box_figure(part: pd.DataFrame, name: str, unit: str) -> go.Figure:
    fig = go.Figure()
    for side in ("before", "after"):
        s = part[part["side"] == side]
        if s.empty:
            continue
        fig.add_trace(go.Box(y=s["value"], x=s["period"], name=s["period"].iloc[0], boxpoints="all", jitter=0.4, pointpos=0,
                             marker=dict(color=SIDE_COLORS[side], size=4, opacity=0.6), line=dict(color=SIDE_COLORS[side]),
                             customdata=s["Datetime"].dt.strftime("%b %Y"), hovertemplate="%{customdata}: %{y:.3g}<extra></extra>"))
    fig.update_layout(showlegend=False, hovermode="closest")
    fig.update_yaxes(title_text=name + (f" ({unit})" if unit else ""))
    return fig


def change_figure(means: pd.DataFrame, names: dict) -> go.Figure:
    m = means.dropna(subset=["change_pct"])
    colors = [theme.HIGHER if v > 0 else theme.LOWER for v in m["change_pct"]]   # the ends of the one scale of a direction
    fig = go.Figure(go.Bar(x=[names.get(s, s) for s in m["series"]], y=m["change_pct"], marker_color=colors,
                           text=[f"{v:+.1f}%" for v in m["change_pct"]], textposition="outside",
                           hovertemplate="%{x}: %{y:+.2f}%<extra></extra>"))
    fig.add_hline(y=0, line_color="#212529", line_width=1)
    fig.update_yaxes(title_text="change of the mean, after vs before (%)")
    fig.update_layout(hovermode="closest")
    return fig


def render(out: Path, state: dict) -> None:
    tests, means, dist = read(out)
    label = tests["response_label"]
    names = {s: theme.series_name(s, label) for s in [*means["series"], "response_trials"]}
    st.write(f"Are the values after {tests['split_date']} different from those before? Each series is compared on its own "
             "months; the response on its measured months only.")
    st.write(overview(tests))
    compared = [s for s, e in tests["series"].items() if e["tested"]]
    if tests.get("trials") and tests["trials"]["tested"]:
        compared.append("response_trials")
    if compared:
        default = compared.index("response") if "response" in compared else 0
        col = st.selectbox("Series", compared, index=default, format_func=names.get, key=f"{KEY}_series")
        e = tests["trials"] if col == "response_trials" else tests["series"][col]
        unit = theme.unit_text(tests["response_unit"]) if col in ("response", "response_trials") else theme.unit_text(tests["units"].get(col))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Values before", e["n_pre"])
        c2.metric("Values after", e["n_post"])
        c3.metric("Change of the mean", f"{e['change_pct']:+.1f}%" if e.get("change_pct") is not None else "—")
        c4.metric("Mann-Whitney p", theme.fmt_p(e["mannwhitney_p"]).lstrip("= "), help=glossary.help_for("Mann-Whitney p"))
        theme.show(box_figure(dist[dist["series"] == col], names[col], unit), height=420, key=f"{KEY}_box")
        st.write(contrast_sentence(names[col], e, unit, response=col in ("response", "response_trials"),
                                   adverse_direction=tests["adverse_direction"]))
    for s, e in tests["series"].items():
        if not e["tested"]:
            st.caption(contrast_sentence(names[s], e, "", response=False, adverse_direction=None))

    st.markdown(f"##### Change of the mean, before → after {tests['split_date']}")
    theme.show(change_figure(means, names), height=380, key=f"{KEY}_change")
    st.caption("Each bar: (mean after − mean before) / |mean before|. Red: the mean went up; blue: it went down. The heatwave "
               "metrics are shown for their means only. How to read it: a series with a trend always differs between an early "
               "and a late period, so a difference here does not date a change; the box plots show every month, to see whether "
               "the two sides overlap.")
    with st.expander("Tables and downloads"):
        rows = [{"series": names[s], "months before": e["n_pre"], "months after": e["n_post"], "mean before": e.get("mean_pre"),
                 "mean after": e.get("mean_post"), "change %": e.get("change_pct"),
                 "change toward the adverse direction %": e.get("change_toward_adverse_pct"),
                 "Mann-Whitney p": e.get("mannwhitney_p"), "p after BH": e.get("p_bh"), "why not": e.get("reason", "")}
                for s, e in tests["series"].items()]
        table = pd.DataFrame(rows)
        theme.dataframe(table)
        st.download_button("Before/after tests (CSV)", table.to_csv(index=False).encode(), "before_after_tests.csv", "text/csv",
                           key=f"{KEY}_dl_tests")
        st.download_button("Values of each side (CSV)", dist.assign(series=dist["series"].map(names.get)).to_csv(index=False).encode(),
                           "before_after_values.csv", "text/csv", key=f"{KEY}_dl_values")
