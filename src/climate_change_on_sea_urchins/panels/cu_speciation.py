"""Panel of the copper speciation (cu_speciation in the engine): `cu_speciation_decomposition.csv` and
`cu_speciation_summary.json`. The charts of the "chemistry or biology" section of the case's dashboard: the four numbers, the
measured and corrected series in time, the attribution of the decline; and the free-copper change the pH predicts."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from .. import analyses
from . import theme
from .thermal_legacy import plain

SECTION = "Chemistry"
CHEMISTRY = "#5aa9e6"       # the share the pH change explains
METHODS = (("literature", "literature factor"), ("carbonate", "carbonate model"))


def read(out: Path):
    summary = json.loads((out / "cu_speciation_summary.json").read_text())
    table = pd.read_csv(out / "cu_speciation_decomposition.csv", parse_dates=["Datetime"])
    return summary, table


def sentence(s: dict, label: str) -> str:
    label = plain(label)
    ph = (f"The mean pH goes from {s['pH_pre_mean']:.3f} before the split date to {s['pH_post_mean']:.3f} after "
          f"(Δ {s['delta_pH']:+.3f}), so the free copper after it is ×{s['fCu_amplification_post_literature']:.3f} the one "
          f"before. ")
    if not s["share_reported"]:
        return ph + (f"The mean of {label} does not fall after the split date ({-s['response_decline_nominal_pct']:+.0f}%): "
                     "there is no decline to share out between the chemistry and the rest.")
    if s["geochemical_share_literature_pct"] <= 0:
        return ph + (f"With less free copper after the split date, the chemistry alone would predict a rise of {label}, not "
                     f"its {s['response_decline_nominal_pct']:.0f}% decline: the pH change explains none of it.")
    if s["geochemical_share_literature_pct"] >= 100:
        return ph + (f"At constant biological sensitivity, the pH change alone could explain all of the "
                     f"{s['response_decline_nominal_pct']:.0f}% decline of {label} (it predicts "
                     f"{s['geochemical_share_literature_pct']:.0f}% of it; {s['geochemical_share_carbonate_pct']:.0f}% with the "
                     "carbonate model).")
    return ph + (f"At constant biological sensitivity, this change would explain at most "
                 f"{s['geochemical_share_literature_pct']:.0f}% of the {s['response_decline_nominal_pct']:.0f}% decline of {label} "
                 f"({s['geochemical_share_carbonate_pct']:.0f}% with the carbonate model); the rest, a decline of "
                 f"{s['response_decline_corrected_literature_pct']:.0f}%, is not explained by the chemistry of copper.")


def glance(out: Path) -> dict:
    """What the results at a glance say of this analysis: its sentence; its p values are descriptive, nothing counted."""
    s, _ = read(out)
    label = json.loads((out / "run.json").read_text())["parameters"]["response_label"]
    return {"headline": sentence(s, label), "passing": None, "note": "not counted: its p values are descriptive"}


def attribution(s: dict) -> pd.DataFrame:
    """The decline in percentage points, split into the part the pH explains and the rest, for both methods."""
    nominal = s["response_decline_nominal_pct"]
    rows = []
    for key, name in METHODS:
        chem = nominal * s[f"geochemical_share_{key}_pct"] / 100.0
        rows.append({"method": name, "explained by the pH (points)": chem, "not explained (points)": nominal - chem,
                     "share explained (%)": s[f"geochemical_share_{key}_pct"],
                     "corrected decline (%)": s[f"response_decline_corrected_{key}_pct"],
                     "Mann-Whitney p": s["biological_residual_mannwhitney_p" + ("_literature" if key == "literature" else "")],
                     "p (Bonferroni over 2)": s["biological_residual_mannwhitney_p" + ("_literature" if key == "literature" else "")
                                                + "_bonferroni"]})
    return pd.DataFrame(rows)


def series_figure(table: pd.DataFrame, s: dict, label: str, unit: str) -> go.Figure:
    split = pd.Timestamp(s["split_date"])
    fig = go.Figure()
    for col, name, color, symbol in ((label, f"{label} as measured", theme.DEEP, "circle"),
                                     (f"{label}_bio_lit", "corrected for the pH (free-copper equivalent)", theme.BAD, "triangle-up")):
        fig.add_trace(go.Scatter(x=table["Datetime"], y=table[col], mode="markers", name=name,
                                 marker=dict(color=color, symbol=symbol, size=7, opacity=0.6)))
    first, last = table["Datetime"].min(), table["Datetime"].max()
    for key, color, dash in (("nominal", theme.DEEP, "solid"), ("literature", theme.BAD, "dash")):
        pre, post = s["means_before_after"][key]
        fig.add_trace(go.Scatter(x=[first, split, None, split, last], y=[pre, pre, None, post, post], mode="lines",
                                 line=dict(color=color, width=2.5, dash=dash), showlegend=False, hoverinfo="skip"))
    fig.add_vline(x=split, line_color="#6c757d", line_dash="dot")
    fig.update_yaxes(title_text=theme.with_unit(label, unit))
    return fig


def attribution_figure(att: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=att["method"], y=att["explained by the pH (points)"], name="explained by the pH change",
                         marker_color=CHEMISTRY, text=[f"{v:.1f} pts" for v in att["explained by the pH (points)"]]))
    fig.add_trace(go.Bar(x=att["method"], y=att["not explained (points)"], name="not explained by the chemistry",
                         marker_color=theme.BAD, text=[f"{v:.1f} pts" for v in att["not explained (points)"]]))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="decline of the measured series (%)")
    return fig


def amplification_figure(table: pd.DataFrame, s: dict) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=table["Datetime"], y=table["fCu_amplification_lit"], name="free copper, literature factor",
                             mode="lines+markers", marker=dict(size=4), line=dict(color=theme.BAD, width=1.5)), secondary_y=False)
    fig.add_trace(go.Scatter(x=table["Datetime"], y=table["fCu_amplification"], name="free copper, carbonate model",
                             mode="lines+markers", marker=dict(size=4), line=dict(color=CHEMISTRY, width=1.5)), secondary_y=False)
    fig.add_trace(go.Scatter(x=table["Datetime"], y=table["pH"], name="pH", mode="lines",
                             line=dict(color=theme.color_of("pH"), width=1, dash="dot")), secondary_y=True)
    fig.add_hline(y=1, line_color="#495057", line_width=1)
    fig.add_vline(x=pd.Timestamp(s["split_date"]), line_color="#6c757d", line_dash="dot")
    fig.update_yaxes(title_text="free copper / reference", secondary_y=False)
    fig.update_yaxes(title_text="pH (total scale)", secondary_y=True, showgrid=False)
    return fig


def render(out: Path, state: dict) -> None:
    s, table = read(out)
    run = json.loads((out / "run.json").read_text())["parameters"]
    label, unit = run["response_label"], run["response_unit"]
    st.write("Is the decline of the response chemistry or biology? When the sea acidifies, more of the copper is free (the "
             "toxic form), so the same nominal concentration acts more: part of a decline could come from the water, not from "
             "the organisms. " + sentence(s, label))
    a, b, c = st.columns(3)
    a.metric("Decline as measured", f"{s['response_decline_nominal_pct']:.0f}%")
    if s["share_reported"]:
        b.metric("Explained by the pH change", f"~{s['geochemical_share_literature_pct']:.0f}%",
                 help="Share of the decline the change of free copper predicted from the pH explains (literature factor).")
        c.metric("Decline not explained", f"{s['response_decline_corrected_literature_pct']:.0f}%")
    else:
        b.metric("Explained by the pH change", "—", help="Not reported: the response does not fall after the split date.")
        c.metric("Decline not explained", "—", help="Not reported: the response does not fall after the split date.")
    e, f, g = st.columns(3)
    e.metric("pH before → after", f"{s['pH_pre_mean']:.3f} → {s['pH_post_mean']:.3f}", f"{s['delta_pH']:+.3f}", delta_color="off")
    f.metric("Carbonate ion (µmol/kg)", f"{s['CO3_pre_umol_kg']:.0f} → {s['CO3_post_umol_kg']:.0f}",
             f"{s['CO3_post_umol_kg'] - s['CO3_pre_umol_kg']:+.1f}", delta_color="off")
    g.metric("Free copper after the split", f"×{s['fCu_amplification_post_literature']:.3f}",
             help=f"Mean after the split date, against the mean before (carbonate model: ×{s['fCu_amplification_post_carbonate']:.3f}).")

    left, right = st.columns([2.4, 1])
    with left:
        st.markdown("##### Measured and corrected for the pH")
        theme.show(series_figure(table, s, label, unit), height=340, key="cu_speciation_series")
    with right:
        st.markdown("##### Where the decline goes")
        if s["share_reported"]:
            theme.show(attribution_figure(attribution(s)), height=340, key="cu_speciation_attribution")
        else:
            st.info("No decline to share out: the mean of the response does not fall after the split date.")
    st.caption("Left: each measured month as measured and multiplied by the free-copper change its pH predicts (the value it "
               "would have at the water chemistry before the split date); lines: the means before and after the split date "
               "(dotted vertical line). If the two series fall alike, the chemistry explains little. Right: the decline of the "
               "measured series split into the part the pH change explains and the rest, with both methods. "
               + p_text(s))

    st.markdown("##### The free copper the pH predicts")
    theme.show(amplification_figure(table, s), height=300, key="cu_speciation_amplification")
    st.caption("Free copper of each month against the mean before the split date, from its pH, temperature and salinity: with "
               "the carbonate model (free copper inversely proportional to the carbonate ion) and with the literature factor "
               "(2.3 times for 0.4 pH units less). Above 1: more free copper than before.")

    with st.expander("Both methods, and the monthly table"):
        if s["share_reported"]:
            att = attribution(s)
            st.dataframe(att.style.format({c: "{:.3g}" for c in att.columns if c != "method"}), hide_index=True,
                         use_container_width=True, column_config=theme.column_help(att))
        st.dataframe(table, hide_index=True, use_container_width=True, column_config=theme.column_help(table))
        st.download_button("Download the monthly table (CSV)", table.to_csv(index=False).encode(), "copper_speciation.csv",
                           "text/csv", key="cu_speciation_download")
    st.caption(limits_text(s))


def limits_text(s: dict) -> str:
    """The limits under the panel, from the summary and the registry's note (ADR-0026)."""
    return (f"Limits: the share is an upper bound (it assumes copper carbonate dominates the inorganic copper); it holds for "
            f"assays in natural seawater of the site, as the study declares; the pH and the salinity are those of the model cell "
            f"nearest the site and the temperature is the monthly mean of the sea-surface temperature, none measured in the "
            f"assays; {analyses.CU_ALKALINITY_NOTE}. Measured months {s['first_month']} to "
            f"{s['last_month']}: {s['n_pre']} before and {s['n_post']} after the split date. The p values compare "
            "autocorrelated months on the two sides of a date: read them as descriptive. " + split_text(s))


def p_text(s: dict) -> str:
    """The descriptive p values, in words (never as a headline number)."""
    text = f"One-sided Mann-Whitney, decline as measured: p {theme.fmt_p(s['nominal_decline_mannwhitney_p'])}"
    if s["share_reported"]:
        text += (f"; decline left once corrected, Bonferroni over 2: p "
                 f"{theme.fmt_p(s['biological_residual_mannwhitney_p_literature_bonferroni'])} (literature factor) and p "
                 f"{theme.fmt_p(s['biological_residual_mannwhitney_p_bonferroni'])} (carbonate model)")
    return text + ". Descriptive."


def split_text(s: dict) -> str:
    """What the declared basis of the split date means for the p values."""
    basis = s.get("split_date_basis")
    if basis == "estimated_from_this_series":
        return "The split date was estimated from this same series: the p values are optimistic."
    if basis == "external":
        return "The split date is external to these data (fixed without looking at them, such as an event known beforehand)."
    return "The study does not say how the split date was chosen: if it was estimated from this same series, the p values are optimistic."
