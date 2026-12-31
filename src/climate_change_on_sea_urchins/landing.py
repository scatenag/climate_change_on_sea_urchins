"""The landing page of the generic app (ADR-0025: presentation and tutorial): what question the tool answers, how it works, what
you need, what you get, and its limits; the two ways in and the guided example. The illustration is SVG drawn here, in the
theme's colours, with no external resource. Every string put into HTML is fixed text of the app or a label of the catalogue."""
from __future__ import annotations

import math

import streamlit as st

from . import analyses, baseline, catalog, chrome, glossary, response_csv, step_site
from . import panels
from .panels import theme

TRY_BUTTON = "Try it now: about 1 minute, no account"
OWN_BUTTON = chrome.OWN_BUTTON
DEMO_BUTTON = step_site.DEMO_BUTTON
SECTIONS_PROMISE = step_site.SECTIONS_PROMISE

SECTION_ICONS = panels.SECTION_ICONS
# The card of the case, in the words of the generic app: its response, its analyses, its results (it says nothing the case found).
CASE_CARD = ("A study already run: the response is a long series of sea-urchin bioassays, with the analyses of the case computed "
             "in advance and shown in its own dashboard. No account needed: a way to see what results look like.")

# One line per analysis (and per data panel). A section's card is made of the lines of the analyses that the command runs now and that
# have a panel (`result_sections`): a line written here for an analysis that does not run yet is never shown.
ANALYSIS_LINES = {
    "data": "Your series and the environment month by month: what was measured and what is missing (never filled in).",
    "heatwaves": "The heatwaves found in the daily sea temperature (Hobday et al. 2016): when, how long, how intense, which category.",
    "mhw_annual_changepoint": "Whether the yearly heatwave series changes level at some year.",
    "timeseries": "The trend of each series (Sen's slope, Mann-Kendall test allowing for autocorrelation), its seasonal cycle, and "
                  "how unusual each month is when all variables are taken together.",
    "period_split": "Each series before and after a date you declare, compared with a rank test.",
    "negative_control": "Whether the negative controls of your assays stay stable (for studies that declare them).",
    "correlations": "How the trends of the series move together (Spearman), descriptive, with p values from effective degrees of "
                    "freedom.",
    "stationarity": "Whether each series keeps a stable mean and variability over time (ADF and KPSS).",
    "mhw_analysis": "The monthly heatwave intensity against your response and each variable: lagged correlation, Granger "
                    "causality, ARDL.",
    "mhw_lag_extra": "What your response does in the months after a heatwave: superposed epochs and a mixed-effects model.",
    "mhw_lag_annual": "Yearly heatwave metrics against the yearly response, with lags in years.",
    "mhw_robustness": "The heatwave-to-response lag checked five other ways: severe heatwaves only, warm-season temperature, "
                      "machine learning, cross mapping, wavelet coherence.",
    "changepoint": "Whether your response changes level at some date, with a test that allows for autocorrelation.",
    "regime_shift": "Where the environmental series split most (descriptive), an environmental index, and early-warning signals.",
    "thermal_legacy": "The heat accumulated above a stress threshold, against your response.",
    "cu_speciation": "For studies that declare copper and tests in natural water of the site: the part of a change that pH could "
                     "explain through copper speciation.",
    "forecast": f"For studies that ask for it ({panels.FORECAST_WAY}): a projection of the response under environmental "
                "scenarios that you declare (not a prediction), with its skill on the past.",
    "dlnm": "How the effect of heatwave exposure spreads over lags (a distributed-lag non-linear model, when R is on the server).",
}


def result_sections() -> list[tuple[str, str, str]]:
    """(section, icon, text) for every section of the results page that has something to show with this version: the data panels
    and the analyses the command runs that have a panel, in the order of the page."""
    ids = list(panels.DATA_PANELS) + [a.id for a in analyses.ANALYSES if a.in_command and panels.panel(a.id) is not None]
    by_section: dict[str, list[str]] = {}
    for i in sorted(ids, key=list(ANALYSIS_LINES).index):          # within a card, the order of ANALYSIS_LINES
        by_section.setdefault(panels.panel(i).SECTION, []).append(ANALYSIS_LINES[i])
    return [(s, SECTION_ICONS[s], " ".join(by_section[s])) for s in panels.SECTIONS if s in by_section]


def _path(points, x0, y0, width, height, lo, hi) -> str:
    n = len(points) - 1
    xy = [(x0 + width * i / n, y0 + height * (1 - (v - lo) / (hi - lo))) for i, v in enumerate(points)]
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in xy)


SVG_WIDTH = 480          # the width of the drawings' viewBox: with text of 15 or more, 11 px or more in the ~360 px a phone leaves


def how_it_works_svg() -> str:
    """Environment → delay → response, stacked: a temperature curve with a heatwave, and under it a response curve that moves some
    months later. Narrow and with large text, so that it reads on a phone too."""
    n, peak, lag = 120, 46, 22                         # samples along the axis; where the heatwave peaks; the delay, in samples
    temp = [math.sin(2 * math.pi * i / 40) + 2.2 * math.exp(-((i - peak) / 5) ** 2) for i in range(n + 1)]
    resp = [0.35 * math.sin(2 * math.pi * i / 40 + 1) - 1.8 * math.exp(-((i - peak - lag) / 8) ** 2) for i in range(n + 1)]
    x0, w = 20, SVG_WIDTH - 40
    xp, xr = x0 + w * peak / n, x0 + w * (peak + lag) / n
    t_path = _path(temp, x0, 72, w, 70, -1.2, 3.3)
    r_path = _path(resp, x0, 236, w, 64, -2.2, 0.6)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} 340" width="100%" role="img" '
        'aria-label="An environmental series with a heatwave, and a biological response that changes some months later" '
        'style="max-width:600px;font-family:sans-serif">'
        f'<rect x="0" y="0" width="{SVG_WIDTH}" height="340" rx="14" fill="white" stroke="#dee2e6"/>'
        f'<text x="20" y="30" font-size="18" font-weight="600" fill="{theme.HEAT_DARK}">Environment</text>'
        f'<text x="20" y="50" font-size="15" fill="#495057">sea temperature, heatwaves, pH, O₂…</text>'
        f'<rect x="{xp - 16:.1f}" y="62" width="32" height="84" rx="6" fill="{theme.HEAT}" opacity="0.15"/>'
        f'<text x="{xp + 20:.1f}" y="76" font-size="15" fill="{theme.HEAT_DARK}">heatwave</text>'
        f'<path d="{t_path}" fill="none" stroke="{theme.HEAT}" stroke-width="3" stroke-linecap="round"/>'
        f'<line x1="{xp:.1f}" y1="148" x2="{xp:.1f}" y2="306" stroke="#6c757d" stroke-dasharray="4 4"/>'
        f'<line x1="{xr:.1f}" y1="170" x2="{xr:.1f}" y2="306" stroke="#6c757d" stroke-dasharray="4 4"/>'
        f'<line x1="{xp + 4:.1f}" y1="174" x2="{xr - 8:.1f}" y2="174" stroke="{theme.DEEP}" stroke-width="2.5"/>'
        f'<polygon points="{xr - 2:.1f},174 {xr - 12:.1f},168 {xr - 12:.1f},180" fill="{theme.DEEP}"/>'
        f'<text x="{xr + 8:.1f}" y="179" font-size="15" font-weight="600" fill="{theme.DEEP}">delay (lag)</text>'
        f'<text x="20" y="206" font-size="18" font-weight="600" fill="{theme.RESPONSE_DARK}">Response</text>'
        f'<text x="20" y="226" font-size="15" fill="#495057">what you measured</text>'
        f'<path d="{r_path}" fill="none" stroke="{theme.RESPONSE}" stroke-width="3" stroke-linecap="round"/>'
        f'<text x="{x0 + w:.1f}" y="328" font-size="15" text-anchor="end" fill="#6c757d">time (months) →</text>'
        '</svg>'
    )


ILLUSTRATION_LABEL = "Illustration — not a result"
# The bars of the illustration, one per lag: drawn by hand, not computed from any data; one stands out, toward lower values.
ILLUSTRATION_BARS = (0.15, -0.22, 0.1, -0.85, -0.3, 0.12, -0.16, 0.07, -0.1, 0.18, -0.08, 0.13, -0.06)
ILLUSTRATION_STANDOUT = 3


def what_you_get_svg() -> str:
    """What step 3 shows first, as a drawing labelled as one: a bar per lag like the chart of step 3, one bar standing out and
    marked as passing the correction, the dashed line of the lag put into a test series, and the key. No number anywhere: the bars
    are fixed shapes, not a result."""
    x0, step, bar, zero, scale = 52, 31, 20, 150, 90
    parts = []
    for i, v in enumerate(ILLUSTRATION_BARS):
        x, h = x0 + i * step, abs(v) * scale
        y = zero - h if v > 0 else zero
        fill, line = ((theme.PASS, theme.OUTLINE[theme.PASS]) if i == ILLUSTRATION_STANDOUT
                      else (theme.NOT_PASS, theme.NOT_PASS_LINE))
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar}" height="{h:.1f}" fill="{fill}" stroke="{line}" stroke-width="1.5"/>')
    xs = x0 + ILLUSTRATION_STANDOUT * step + bar / 2
    low = zero + abs(ILLUSTRATION_BARS[ILLUSTRATION_STANDOUT]) * scale
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} 300" width="100%" role="img" '
        'aria-label="Illustration, not a result: the chart of step 3, a bar for each lag, one standing out at the lag put into a '
        'test series and marked as passing the correction" style="max-width:600px;font-family:sans-serif">'
        f'<rect x="0" y="0" width="{SVG_WIDTH}" height="300" rx="14" fill="white" stroke="#dee2e6" stroke-dasharray="6 4"/>'
        f'<text x="20" y="28" font-size="16" font-weight="600" fill="#495057">{ILLUSTRATION_LABEL}</text>'
        '<text x="20" y="48" font-size="15" fill="#495057">the first chart of the results, lag by lag</text>'
        f'<line x1="{xs:.1f}" y1="64" x2="{xs:.1f}" y2="{low + 4:.1f}" stroke="{theme.DEEP}" stroke-width="2" stroke-dasharray="6 4"/>'
        f'<text x="{xs + 10:.1f}" y="76" font-size="15" fill="{theme.DEEP}">the lag put into a test series</text>'
        f'<line x1="{x0 - 8}" y1="{zero}" x2="{x0 + 12 * step + bar + 8}" y2="{zero}" stroke="#6c757d" stroke-width="1"/>'
        + "".join(parts) +
        f'<text x="{xs:.1f}" y="{low + 20:.1f}" font-size="16" text-anchor="middle" fill="{theme.PASS}">{theme.STAR}</text>'
        f'<text x="{x0 + 12 * step + bar:.1f}" y="262" font-size="15" text-anchor="end" fill="#6c757d">lag (months) →</text>'
        f'<text x="20" y="288" font-size="15" fill="{theme.PASS}">{theme.STAR} passes the correction</text>'
        f'<text x="250" y="288" font-size="15" fill="#495057">grey: does not pass</text>'
        '</svg>'
    )


def environment_labels() -> list[str]:
    """What the tool can download, from the catalogue: the daily temperature, then the monthly variables (a variable that no
    analysis reads is said to be so)."""
    monthly = [catalog.get(i).label + (" (no analysis reads it yet)" if i in analyses.IN_DATASET_ONLY else "")
               for i in catalog.monthly_ids()]
    return [catalog.get(step_site.CATALOG_ID).label, *monthly]


def render(on_choose, own: str, case: str, on_try, on_demo) -> None:
    """The landing page. One primary button, *Try it now*: `on_try()` starts the guided example on the copy of the real
    environment of the Livorno site with the test series. Then `on_choose(choice)`, called with `own` (the three steps with a
    download, which needs an account) or `case`; and, smaller, `on_demo()`, the guided example on the synthetic data of the demo.
    No way in without an account opens on the form of the credentials."""
    chrome.inject_css()
    st.markdown(
        '<div class="ccsu-hero"><h1>Climate Response Explorer</h1>'
        '<div class="ccsu-question">Does your series follow the sea, and after how long?</div>'
        '<p>Relate the sea at your site (temperature and marine heatwaves, and if you wish pH, oxygen, salinity and CO₂, from '
        'Copernicus Marine) to a biological series you measured (fertilization success, an EC50, growth, an index…), month by '
        'month and with delays.</p></div>', unsafe_allow_html=True)

    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("#### 🔬 Try it, then use your own data")
        st.caption("The three steps, guided, on a copy of real Copernicus Marine data off Livorno shipped with the app and a "
                   "test series with a lag you know: you see whether the tool finds it. Nothing to download.")
        st.button(TRY_BUTTON, on_click=on_try, type="primary", use_container_width=True)
        st.caption("Your own site, picked on a map, and your measurements: every analysis your data allow. Needs a free "
                   "Copernicus Marine account.")
        st.button(OWN_BUTTON, on_click=on_choose, args=(own,), use_container_width=True)
        st.button(DEMO_BUTTON, on_click=on_demo,
                  help="The three steps on SYNTHETIC data generated by the app for a fictitious site: no account, no "
                       f"download; {SECTIONS_PROMISE}.")
    with right.container(border=True):
        st.markdown("#### 🌊 The sea-urchin case")
        st.caption(CASE_CARD)
        st.button("The sea-urchin case", on_click=on_choose, args=(case,), use_container_width=True)

    st.markdown("### How it works")
    st.markdown(how_it_works_svg(), unsafe_allow_html=True)
    st.markdown(chrome.cards([(icon, f"{step} · {title}", text) for (step, title, text), icon in zip(chrome.STEPS, chrome.STEP_ICONS)],
                            columns_css="ccsu-steps"), unsafe_allow_html=True)

    need, get = st.columns(2)
    with need:
        st.markdown("### What you need")
        st.markdown(
            "- **A site at sea, anywhere in the world** (the Mediterranean has finer products): click it on the map, or type its latitude and longitude.\n"
            f"- **Your measurements as a CSV file**: a date and a value per row (one row per measurement or per month), up to "
            f"{response_csv.MAX_BYTES // 1_000_000} MB. From Excel: *Save as CSV UTF-8*. No file yet? A test series with a known "
            "lag is generated for you.\n"
            "- **A free Copernicus Marine account** (marine.copernicus.eu): the environmental data are downloaded with it. Your "
            "credentials are used for that download only and never saved. What can be downloaded (from the catalogue): "
            + "; ".join(environment_labels()) + f". Not needed for *{TRY_BUTTON}*, which uses a copy of real data off Livorno "
            f"shipped with the app. Not needed either for *{DEMO_BUTTON}*, which generates synthetic data.\n"
            f"- **A baseline** of at least {baseline.MIN_YEARS} years ({baseline.STANDARD_YEARS} recommended): the years that "
            "define \"normal\" at your site. A period is suggested.")
    with get:
        st.markdown("### What you get")
        st.markdown(
            "- **The lagged correlation** between the temperature anomaly and your series, lag by lag: first differences of the "
            "monthly anomalies, a correction for the number of lags tested, said in words.\n"
            "- **Every other analysis your data allow**, in sections, with charts you can download as images; for each one that "
            "does not run, the reason.\n"
            "- **The study file** (`study.yaml`), so the same analysis can be run again.")
    st.markdown(what_you_get_svg(), unsafe_allow_html=True)            # the whole width: in a half column its text would be small
    st.caption("Drawn by hand to show the kind of chart step 3 gives, not computed from any data. With a test series, the "
               "dashed line marks the lag that was put in; whether a bar passes the correction depends on your data.")
    st.markdown("#### The sections of the results")
    st.caption("An analysis runs only when your data allow it; the results page says which ones ran, how many tests each made, "
               "and why the others did not.")
    st.markdown(chrome.cards([(icon, name, line) for name, icon, line in result_sections()]), unsafe_allow_html=True)

    st.markdown("### What it can and cannot tell you")
    st.markdown(
        "- It finds **associations**, possibly delayed. An association is not a cause: another factor may drive both series.\n"
        "- The environment is a **reanalysis**: a model of the sea constrained by observations, averaged over the grid cells "
        "around your site (a few kilometres each). Near a coast, a lagoon or a strait the grid cell may not represent the water "
        "your organisms live in.\n"
        "- Seasonal, autocorrelated series make ordinary tests too optimistic. The lagged correlation works on first differences of "
        "the monthly anomalies and corrects for the number of lags tested, but not for autocorrelation (its limits say how much "
        "that matters); some analyses of the sections allow for autocorrelation, others are descriptive. Each analysis says how "
        "many tests it ran. A lag that does not pass the correction is not evidence of no effect.\n"
        "- Nothing is filled in silently: a month without a measurement stays without one.")
    glossary.render()
