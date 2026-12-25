"""The landing page of the generic app (ADR-0025: presentation and tutorial): what question the tool answers, how it works, what
you need, what you get, and its limits; the two ways in and the guided example. The illustration is SVG drawn here, in the
theme's colours, with no external resource. Every string put into HTML is fixed text of the app or a label of the catalogue."""
from __future__ import annotations

import math

import streamlit as st

from . import analyses, baseline, catalog, chrome, glossary, response_csv, step_site
from .panels import theme

TOUR_BUTTON = "🧭 Take the guided example"

FAMILIES = {
    "Data": ("🗂️", "Your series and the environment month by month: what was measured, what is missing (never filled in), where "
                   "each series starts and ends."),
    "Time series": ("📈", "The trend of each series (Sen's slope, Mann-Kendall test allowing for autocorrelation), its seasonal "
                          "cycle, and how unusual each month is when all variables are taken together."),
    "Marine heatwaves": ("🌡️", "The heatwaves found in the daily sea temperature (Hobday et al. 2016): when, how long, how intense, "
                               "which category, year by year."),
    "Heatwaves and response": ("⏱️", "What your response does in the months and years after a heatwave: superposed epochs, a "
                                     "mixed-effects model, annual lags."),
    "Before / after": ("⚖️", "Each series before and after a date you declare, compared with a rank test."),
    "Correlations": ("🔗", "How the trends of the series move together (Spearman), with p values that allow for autocorrelation."),
    "Stationarity": ("〰️", "Whether each series keeps a stable mean and variability over time (ADF and KPSS), an assumption of "
                          "many tests."),
    "Regime shift": ("🔀", "Abrupt changes and accumulated stress: change points, the thermal dose above a threshold, the part of "
                          "a change that pH could explain through copper speciation."),
    "Forecast": ("🔮", "Where the response could go under environmental scenarios that you declare."),
}


def _path(points, x0, y0, width, height, lo, hi) -> str:
    n = len(points) - 1
    xy = [(x0 + width * i / n, y0 + height * (1 - (v - lo) / (hi - lo))) for i, v in enumerate(points)]
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in xy)


def how_it_works_svg() -> str:
    """Environment → delay → response: a temperature curve with a heatwave, and a response curve that moves some months later."""
    n, peak, lag = 120, 46, 22                         # samples along the axis; where the heatwave peaks; the delay, in samples
    temp = [math.sin(2 * math.pi * i / 40) + 2.2 * math.exp(-((i - peak) / 5) ** 2) for i in range(n + 1)]
    resp = [0.35 * math.sin(2 * math.pi * i / 40 + 1) - 1.8 * math.exp(-((i - peak - lag) / 8) ** 2) for i in range(n + 1)]
    x0, w = 150, 700
    xp, xr = x0 + w * peak / n, x0 + w * (peak + lag) / n
    t_path = _path(temp, x0, 30, w, 80, -1.2, 3.3)
    r_path = _path(resp, x0, 160, w, 80, -2.2, 0.6)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 270" width="100%" role="img" '
        'aria-label="An environmental series with a heatwave, and a biological response that changes some months later" '
        'style="max-width:900px;font-family:sans-serif">'
        f'<rect x="0" y="0" width="900" height="270" rx="14" fill="white" stroke="#dee2e6"/>'
        f'<text x="20" y="62" font-size="15" font-weight="600" fill="{theme.HEAT_DARK}">Environment</text>'
        f'<text x="20" y="82" font-size="12" fill="#495057">sea temperature,</text>'
        f'<text x="20" y="97" font-size="12" fill="#495057">heatwaves, pH, O₂…</text>'
        f'<text x="20" y="192" font-size="15" font-weight="600" fill="{theme.RESPONSE}">Response</text>'
        f'<text x="20" y="212" font-size="12" fill="#495057">what you measured</text>'
        f'<rect x="{xp - 14:.1f}" y="24" width="28" height="92" rx="6" fill="{theme.HEAT}" opacity="0.15"/>'
        f'<text x="{xp:.1f}" y="20" font-size="12" text-anchor="middle" fill="{theme.HEAT_DARK}">heatwave</text>'
        f'<path d="{t_path}" fill="none" stroke="{theme.HEAT}" stroke-width="3" stroke-linecap="round"/>'
        f'<path d="{r_path}" fill="none" stroke="{theme.RESPONSE}" stroke-width="3" stroke-linecap="round"/>'
        f'<line x1="{xp:.1f}" y1="118" x2="{xp:.1f}" y2="250" stroke="#6c757d" stroke-dasharray="4 4"/>'
        f'<line x1="{xr:.1f}" y1="140" x2="{xr:.1f}" y2="250" stroke="#6c757d" stroke-dasharray="4 4"/>'
        f'<line x1="{xp + 4:.1f}" y1="138" x2="{xr - 8:.1f}" y2="138" stroke="{theme.DEEP}" stroke-width="2.5"/>'
        f'<polygon points="{xr - 2:.1f},138 {xr - 12:.1f},132 {xr - 12:.1f},144" fill="{theme.DEEP}"/>'
        f'<text x="{(xp + xr) / 2:.1f}" y="132" font-size="13" font-weight="600" text-anchor="middle" fill="{theme.DEEP}">'
        'delay (lag)</text>'
        f'<text x="{x0 + w:.1f}" y="262" font-size="12" text-anchor="end" fill="#6c757d">time (months) →</text>'
        '</svg>'
    )


def environment_labels() -> list[str]:
    """What the tool can download, from the catalogue: the daily temperature, then the monthly variables (a variable that no
    analysis reads is said to be so)."""
    monthly = [catalog.get(i).label + (" (no analysis reads it yet)" if i in analyses.IN_DATASET_ONLY else "")
               for i in catalog.monthly_ids()]
    return [catalog.get(step_site.CATALOG_ID).label, *monthly]


def render(on_choose, own: str, case: str, on_tour) -> None:
    """The landing page. `on_choose(choice)` is called by the two buttons with `own` or `case`; `on_tour()` starts the guided
    example."""
    chrome.inject_css()
    st.markdown(
        '<div class="ccsu-hero"><h1>Climate Response Explorer</h1>'
        '<div class="ccsu-question">Does the sea leave a mark on your organisms, and after how long?</div>'
        '<p>Relate the sea at your site (temperature and marine heatwaves, and if you wish pH, oxygen, salinity and CO₂, from '
        'Copernicus Marine) to a biological series you measured (fertilization success, an EC50, growth, an index…), month by '
        'month and with delays, using tests that allow for seasons, trends and autocorrelation.</p></div>', unsafe_allow_html=True)

    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("#### 🔬 Your own data")
        st.caption("Pick a site on a map, upload your measurements, run every analysis your data allow. Needs a free "
                   "Copernicus Marine account.")
        st.button("Your own data", on_click=on_choose, args=(own,), type="primary", use_container_width=True)
        st.button(TOUR_BUTTON, on_click=on_tour, use_container_width=True,
                  help="The three steps with a test series whose lag is known: you see the tool find it.")
    with right.container(border=True):
        st.markdown("#### 🌊 The sea-urchin case")
        st.caption("A complete worked example: a long series of sea-urchin bioassays with every analysis already computed. "
                   "No account needed: a good way to see what the results look like.")
        st.button("The sea-urchin case", on_click=on_choose, args=(case,), use_container_width=True)

    st.markdown("### How it works")
    st.markdown(how_it_works_svg(), unsafe_allow_html=True)
    st.markdown(chrome.cards([(icon, f"{step} · {title}", text) for (step, title, text), icon in zip(chrome.STEPS, chrome.STEP_ICONS)],
                            columns_css="ccsu-steps"), unsafe_allow_html=True)

    need, get = st.columns(2)
    with need:
        st.markdown("### What you need")
        st.markdown(
            "- **A site in the Mediterranean**: click it on the map, or type its latitude and longitude.\n"
            f"- **Your measurements as a CSV file**: a date and a value per row (one row per measurement or per month), up to "
            f"{response_csv.MAX_BYTES // 1_000_000} MB. From Excel: *Save as CSV UTF-8*. No file yet? A test series with a known "
            "lag is generated for you.\n"
            "- **A free Copernicus Marine account** (marine.copernicus.eu): the environmental data are downloaded with it. Your "
            "credentials are used for that download only and never saved. What can be downloaded (from the catalogue): "
            + "; ".join(environment_labels()) + ".\n"
            f"- **A baseline** of at least {baseline.MIN_YEARS} years ({baseline.STANDARD_YEARS} recommended): the years that "
            "define \"normal\" at your site. A period is suggested.")
    with get:
        st.markdown("### What you get")
        st.markdown(
            "- **The lagged correlation** between the temperature anomaly and your series, lag by lag, corrected for multiple "
            "testing, said in words.\n"
            "- **Every other analysis your data allow**, in sections, with charts you can download as images; for each one that "
            "does not run, the reason.\n"
            "- **The study file** (`study.yaml`), so the same analysis can be run again.")
    st.markdown("#### The sections of the results")
    st.caption("An analysis runs only when your data allow it; the results page says which ones ran, how many tests each made, "
               "and why the others did not.")
    st.markdown(chrome.cards([(icon, name, line) for name, (icon, line) in FAMILIES.items()]), unsafe_allow_html=True)

    st.markdown("### What it can and cannot tell you")
    st.markdown(
        "- It finds **associations**, possibly delayed. An association is not a cause: another factor may drive both series.\n"
        "- The environment is a **reanalysis**: a model of the sea constrained by observations, averaged over the grid cells "
        "around your site (a few kilometres each). Near a coast, a lagoon or a strait the grid cell may not represent the water "
        "your organisms live in.\n"
        "- Seasonal, autocorrelated series make ordinary tests too optimistic: the tool uses null models and corrections, and "
        "says how many tests each analysis ran. A lag that does not pass the correction is not evidence of no effect.\n"
        "- Nothing is filled in silently: a month without a measurement stays without one.")
    glossary.render()
