"""The glossary of the generic app: the words of the results page a biologist may not know, in plain language. Shown on the landing
page and on the results page. Each definition says what the word means in this tool; none says what a result is."""
from __future__ import annotations

import streamlit as st

from . import baseline

EXPANDER_LABEL = "📖 Glossary: the words of the results, in plain language"

TERMS = (
    ("Response series", "The biological quantity you measured over time (fertilization success, an EC50, a growth rate, an "
     "index...). The tool does not assume it is a biomarker: you say what it is, and which way it moves when the organisms do worse "
     "(the adverse direction)."),
    ("Adverse direction", "Whether lower or higher values of your response mean that the organisms are doing worse. You declare "
     "it; the tool never guesses it from the name, and it uses it to say whether an association goes toward the worse."),
    ("Baseline (climatology)", "The years whose temperatures define what is \"normal\" for each day of the year at your site. "
     f"Anomalies and heatwaves are measured against it; {baseline.STANDARD_YEARS} years is the usual recommendation, "
     f"{baseline.MIN_YEARS} the minimum here."),
    ("Anomaly", "How far a value is from the normal value of the same time of year (from the baseline): a July 1 °C warmer than "
     "the average July has an anomaly of +1 °C. Using anomalies removes the ordinary seasonal cycle."),
    ("Marine heatwave", "A period of at least 5 consecutive days in which the sea temperature is above the 90th percentile of the "
     "baseline for that day of the year; two events separated by 2 days or less count as one (the definition of Hobday et al. "
     "2016)."),
    ("Heatwave category", "Moderate, Strong, Severe or Extreme: the distance of the event's peak from the normal value, counted in "
     "units of the distance between the normal value and the 90th-percentile threshold (1–2, 2–3, 3–4, more than 4 units; "
     "Hobday et al. 2018)."),
    ("Lag", "The delay, in months (or years), between a change in the environment and the change in the response that is compared "
     "with it. A lag of 3 months pairs the temperature of January with the response of April."),
    ("First difference", "The change from one month to the next (this month minus the previous one). Correlating changes instead "
     "of levels removes slow shared trends, which otherwise make two unrelated series look correlated."),
    ("Correlation (Spearman's r)", "A number from −1 to +1 saying how consistently two series rise and fall together, using the "
     "ranks of the values (so a few extreme values weigh less). 0 means no monotonic association."),
    ("Autocorrelation", "The tendency of a series to resemble itself from one month to the next: a warm month is usually followed "
     "by another warm month. It means there are fewer independent observations than months, so ordinary tests find "
     "\"significant\" results too often unless they allow for it."),
    ("Effective degrees of freedom", "The number of truly independent observations once autocorrelation is allowed for; always "
     "fewer than the months. The tool uses it to compute more honest p values for correlations."),
    ("p value", "How surprising the observed result would be if there were no real association. A small p (below the threshold "
     "of the study, usually 0.05) means the result would be rare by chance alone; it is not the probability that the association "
     "is real, nor a measure of its size."),
    ("Multiple testing", "Running many tests (13 lags, several variables...) makes some \"significant\" results appear by chance: "
     "with 20 tests at 0.05, about one is expected even when nothing is there. Corrections adjust for this."),
    ("Benjamini-Hochberg (BH) correction", "A correction for multiple testing that controls the false discovery rate: among the "
     "results declared significant, the expected share of false ones stays below the threshold. Less strict than Bonferroni."),
    ("Bonferroni correction", "The strictest common correction for multiple testing: each p value is multiplied by the number of "
     "tests. It controls the chance of even one false positive, and so it can miss real but modest effects."),
    ("Trend (Sen's slope, Mann-Kendall)", "Sen's slope is the median of the slopes between all pairs of months: a robust rate of "
     "change per year. The Mann-Kendall test says whether the series rises or falls consistently; the version used here allows for "
     "autocorrelation."),
    ("Seasonal decomposition", "Splitting a series into a slow trend, a repeating seasonal cycle and what is left (the residual), "
     "so each part can be looked at on its own."),
    ("PCA anomaly", "Principal component analysis summarises several environmental variables at once. The anomaly is how poorly "
     "a PCA learned on the earlier months reproduces each new month: a large value means the variables combine in an unusual "
     "way."),
    ("Stationarity (ADF, KPSS)", "A series is stationary when its mean and variability do not drift over time. Many tests assume "
     "it. ADF tests the hypothesis \"not stationary\", KPSS the hypothesis \"stationary\": reading both together tells a "
     "stable series from a trending or wandering one."),
    ("Granger causality", "A test of whether the past of one series improves the prediction of another beyond the other's own "
     "past. Despite the name, it shows predictive information, not a cause."),
    ("ARDL model", "Autoregressive distributed-lag model: a regression of the response on its own past values and on past values "
     "of an environmental series, to estimate how the effect is spread over lags."),
    ("Superposed epoch analysis", "The response is lined up on the peak month of every heatwave (month 0) and averaged month by month "
     "before and after, then compared with the same months in years shifted away from the events. It shows a typical response "
     "around an event."),
    ("Mixed-effects model", "A regression with a part shared by all the events (for example how the response changes in the months "
     "after a heatwave) and a part specific to each event, so that measurements after the same event are not treated as "
     "independent."),
    ("Change point", "A date at which the level of a series shifts abruptly. The tests here look for the most likely date and say "
     "whether the shift is larger than chance would give, allowing for autocorrelation."),
    ("Thermal dose", "The heat accumulated above a stress threshold over a period, in degree-days (like the Degree Heating Weeks "
     "used for corals): two weeks 1 °C above the threshold give 14 °C·days."),
    ("Copper speciation", "Copper in sea water is present in several chemical forms, and the toxic free ion depends on pH. This "
     "analysis estimates how much of a change in a toxicity endpoint a change of pH alone could explain."),
    ("DLNM", "Distributed-lag non-linear model (Gasparrini et al. 2010): it estimates at once how the response depends on the size "
     "of an exposure (for example heatwave intensity) and on the delay, letting the effect be curved in both. Needs R on the "
     "server."),
    ("Minimum detectable effect", "The smallest correlation that the number of observations available would detect 8 times in "
     "10; a result that is not significant with a large minimum detectable effect says little about the absence of an effect."),
    ("Reanalysis grid cell", "The environmental data are not measured at your site: they come from a model of the sea constrained "
     "by observations, on a grid of cells a few kilometres wide. Near a coast, a lagoon or a strait the cell may not represent the "
     "water your organisms live in."),
    ("Test series with a known lag", "A response generated by the tool from your site's temperature, with a delay you choose. "
     "Running the analyses on it shows whether the tool finds the lag that was put in: a check of the tool, not a measurement."),
)


def render(*, expanded: bool = False) -> None:
    with st.expander(EXPANDER_LABEL, expanded=expanded):
        st.markdown("\n".join(f"- **{term}** — {text}" for term, text in TERMS))
