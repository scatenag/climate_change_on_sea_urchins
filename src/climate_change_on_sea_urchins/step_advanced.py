"""Step 2, advanced options: every choice of the study that the analyses of the engine read, in the app, folded away by default
(M1.9, ADR-0025). A study built without opening them is the one step 2 always built.

- **Defaults from the specification.** The value a widget starts from, and the default its help states, is the default of the
  pydantic model of `study_spec` (one source: no number is repeated here); the range in the help is the model's too.
- **Only what differs is written.** `overrides` keeps only the values that differ from the default; `apply` merges them into the
  study that step 2 writes, so a study stays as short as its choices.
- **The specification validates.** The values are checked by `StudySpec` on the study step 2 is about to write; each error is shown
  under the option it is about (from the error's location), never swallowed, and the study is not built while there is one.
- **An option of an analysis that is off for this study** (the registry, `analyses.evaluate`, on what the study declares) is shown
  disabled, with the reason once above its group, and is not written. The options that turn an analysis on (the split date, the
  control columns, the contaminant, the forecast) are never disabled by it. R is not checked here: the DLNM's options stay on, and
  step 3 says whether it ran (PROVISIONAL, ADR-0025).
- **Round trip.** The values live in the session (`ctx.data`), so a widget that is not drawn in a run (another file chosen, the
  other source) comes back with them; with none in the session they are read back from the study.yaml of the session folder
  (`values_from_study`).

What the user types is untrusted: names are limited to plain characters (as in step 2), and the messages of the specification,
which can quote a value, are shown as code, never as Markdown. Only functions here; the values live in `ctx.data`."""
from __future__ import annotations

import copy
import json
import math
import re
import shutil
import types
import typing
from dataclasses import dataclass
from pathlib import Path

import annotated_types
import streamlit as st
import yaml
from pydantic import ValidationError
from pydantic_core import PydanticUndefined

from . import analyses, catalog, cu_speciation, demo, glossary, negative_control, panels
from .dlnm import EXPOSURE_LABELS
from .panels.theme import unit_text
from .study_spec import (AnalysisSpec, AnnualSpec, BreaksSpec, CcmEmbeddingSpec, CorrelationsSpec, DlnmSpec, ForecastSpec,
                         MhwLagsSpec, ResponseCsvSourceSpec, ResponseSourceSpec, ResponseSpec, SeaSpec, StudySpec,
                         ThermalDoseSpec, ThermalThresholdDeclared, ThermalThresholdMMM)

EXPANDER = "Advanced options — defaults are fine for most studies"
VALUES_KEY = "advanced"                 # in ctx.data: the values of the widgets, by key
GENERAL = "All sections"
MAX_SCENARIOS = 3
PREFIX = "adv_"
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December")
FROM_CLIMATOLOGY = "From the climatology (the three warmest months of the baseline)"
FROM_WARM_SEASON = "From the climatology (January, or July when the warmest month is November to April)"
_CAS = re.compile(r"\d{2,7}-\d{2}-\d")
_FLOAT = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")      # a number as people write it: no "_", no nan or inf
_INT = re.compile(r"[+-]?\d+")
# the discriminator values pydantic puts in an error's location, read from the models
_TAGS = {v for m, f in ((ResponseSourceSpec, "type"), (ResponseCsvSourceSpec, "type"), (ThermalThresholdMMM, "method"),
                        (ThermalThresholdDeclared, "method")) for v in typing.get_args(m.model_fields[f].annotation)}


@dataclass(frozen=True)
class Option:
    path: tuple                # where the value goes: ("analysis", ...) or ("response", ...) (the first response)
    section: str               # GENERAL or a section of the results page (panels.SECTIONS)
    label: str
    help: str
    kind: str                  # int float choice text number_text int_text numbers ints multiselect season start_month checkbox
    model: type | None = None  # the pydantic model whose field gives the default and the range
    field: str | None = None
    index: int | None = None   # one element of a list field
    block: str | None = None   # the analysis (registry id) the option belongs to: its group, and what disables it
    gated: bool = True         # disabled when the block's analysis is off (False: the option is what turns it on)
    term: str | None = None    # a word of the glossary
    choices: dict | None = None


OPTIONS: tuple[Option, ...] = (
    # every section
    Option(("analysis", "alpha"), GENERAL, "Significance level", "A p value below this is called significant in the texts and "
           "verdicts of the sections of the results, and it sets their corrections for multiple tests, the first result of step 3 "
           "(the lagged correlation of the temperature anomaly) and the verdict on the test series included. The stationarity "
           "tests use the conventional 0.05, independent of the study's level: the KPSS p is tabulated only between 0.01 and "
           "0.10.", "float", AnalysisSpec, "alpha",
           term="p value"),
    Option(("analysis", "max_lag_months"), GENERAL, "Longest lag tested (months)", "Lags from 0 to this many months are tested, in "
           "the first result of step 3 and in the heatwave analyses; more lags make more tests. The temperature of step 1 starts "
           f"early enough for lags up to {AnalysisSpec().max_lag_months} months: a longer lag removes pairs at the start.", "int",
           AnalysisSpec, "max_lag_months", term="Lag"),
    Option(("analysis", "seed"), GENERAL, "Seed of the random steps", "The same seed gives the same bootstrap, surrogates and "
           "machine-learning results; another seed shows how much they move by chance.", "int", AnalysisSpec, "seed"),
    # Time series
    Option(("analysis", "decomposition"), "Time series", "Seasonal decomposition model", "How the seasonal cycle is separated "
           "from the trend of each series; it also changes the trends whose correlations the Correlations section shows.", "choice", AnalysisSpec, "decomposition", block="timeseries",
           term="Seasonal decomposition",
           choices={"additive": "Additive: the seasonal cycle adds the same amount every year",
                    "multiplicative": "Multiplicative: the seasonal cycle grows with the level (only for values above 0)"}),
    # Heatwaves and response
    Option(("analysis", "mhw_lags", "ardl_response_lags"), "Heatwaves and response", "Past months of the response in the ARDL "
           "model", "How many of its own past months the response is regressed on, next to the heatwave metric.", "int",
           MhwLagsSpec, "ardl_response_lags", block="mhw_analysis", term="ARDL model"),
    Option(("analysis", "mhw_lags", "warm_season_months"), "Heatwaves and response", "Warm season of the robustness battery",
           "The three months whose mean temperature is compared with the response.", "season", MhwLagsSpec,
           "warm_season_months", block="mhw_robustness"),
    Option(("analysis", "mhw_lags", "ccm_embedding", "E"), "Heatwaves and response", "Cross mapping: embedding dimension (E)",
           "How many past values describe the state of a series in convergent cross mapping.", "int", CcmEmbeddingSpec, "E",
           block="mhw_robustness", term="Convergent cross mapping (CCM)"),
    Option(("analysis", "mhw_lags", "ccm_embedding", "tau"), "Heatwaves and response", "Cross mapping: delay (months)",
           "Months between those past values.", "int", CcmEmbeddingSpec, "tau", block="mhw_robustness",
           term="Convergent cross mapping (CCM)"),
    Option(("analysis", "mhw_lags", "wavelet_band_months", 0), "Heatwaves and response", "Wavelet band: shortest period (months)",
           "The shortest period at which the two series are compared.", "int", MhwLagsSpec, "wavelet_band_months", index=0,
           block="mhw_robustness", term="Wavelet coherence"),
    Option(("analysis", "mhw_lags", "wavelet_band_months", 1), "Heatwaves and response", "Wavelet band: longest period (months)",
           "The longest period at which the two series are compared.", "int", MhwLagsSpec, "wavelet_band_months", index=1,
           block="mhw_robustness", term="Wavelet coherence"),
    Option(("analysis", "mhw_lags", "wavelet_surrogates"), "Heatwaves and response", "Wavelet: shifted copies of the response",
           "More copies make the p value finer and the analysis slower.", "int", MhwLagsSpec, "wavelet_surrogates",
           block="mhw_robustness", term="Wavelet coherence"),
    Option(("analysis", "mhw_lags", "ml_permutation_repeats"), "Heatwaves and response", "Machine learning: shuffles per feature",
           "Repeats of the permutation importance; more are steadier and slower (about 1 s each on 20 years).", "int",
           MhwLagsSpec, "ml_permutation_repeats", block="mhw_robustness", term="Out-of-sample R²"),
    Option(("analysis", "sea", "lags_before_months"), "Heatwaves and response", "Months before the peak in the composite",
           "How far before each heatwave peak the response is lined up; the months after are the longest lag.", "int", SeaSpec,
           "lags_before_months", block="mhw_lag_extra", term="Superposed epoch analysis"),
    Option(("analysis", "sea", "bootstrap"), "Heatwaves and response", "Draws of the seasonal null",
           "More draws make the p values finer and the analysis slower.", "int", SeaSpec, "bootstrap", block="mhw_lag_extra",
           term="Superposed epoch analysis"),
    Option(("analysis", "annual", "years", 0), "Heatwaves and response", "First year of the yearly analyses (empty: every "
           "complete year)", "Limits the yearly response and the change point of the yearly heatwave series to these years; give "
           "both years or neither.", "int_text", AnnualSpec, "years", index=0, block="mhw_lag_annual"),
    Option(("analysis", "annual", "years", 1), "Heatwaves and response", "Last year of the yearly analyses (empty: every complete "
           "year)", "Give both years or neither.", "int_text", AnnualSpec, "years", index=1, block="mhw_lag_annual"),
    Option(("analysis", "annual", "year_start_month"), "Heatwaves and response", "First month of the year of the yearly analyses",
           "Every yearly analysis counts a year from this month; a heatwave counts in the year it starts, and a year is named "
           "by the year it starts in (2004–05 when it starts in July). By default the year starts in January, or in July when the "
           "warmest month of the baseline climatology falls in November to April, so that a summer across the turn of the year is "
           "not split; the warm season above does not change it. At a weakly seasonal tropical site the warmest month, and so "
           "the start, can flip between neighbouring months, but no summer is split there.", "start_month", AnnualSpec, "year_start_month", block="mhw_lag_annual"),
    Option(("analysis", "annual", "min_response_months"), "Heatwaves and response", "Measured months that make a year of the "
           "response", "A year with fewer measured months is left out, with the reason.", "int", AnnualSpec,
           "min_response_months", block="mhw_lag_annual"),
    Option(("analysis", "annual", "max_lag_years"), "Heatwaves and response", "Longest lag in years", "Lags from 0 to this many "
           "years are tested.", "int", AnnualSpec, "max_lag_years", block="mhw_lag_annual", term="Lag"),
    Option(("analysis", "dlnm", "exposure"), "Heatwaves and response", "DLNM exposure", "The monthly heatwave metric the model "
           "reads.", "choice", DlnmSpec, "exposure", block="dlnm", term="DLNM", choices=dict(EXPOSURE_LABELS)),
    Option(("analysis", "dlnm", "var_df"), "Heatwaves and response", "DLNM: degrees of freedom of the exposure", "How curved the "
           "effect of the exposure size may be.", "int", DlnmSpec, "var_df", block="dlnm", term="DLNM"),
    Option(("analysis", "dlnm", "lag_df"), "Heatwaves and response", "DLNM: degrees of freedom over the lags", "How curved the "
           "effect over the lags may be: 3 gives a parabola, 4 or more a piecewise cubic spline.", "int", DlnmSpec, "lag_df", block="dlnm",
           term="DLNM"),
    Option(("analysis", "dlnm", "surrogates"), "Heatwaves and response", "DLNM: time shifts of the exposure", "More shifts make "
           "the p value finer and the analysis slower.", "int", DlnmSpec, "surrogates", block="dlnm", term="DLNM"),
    # Before / after
    Option(("response", "split_date"), "Before / after", "Date that splits the series into before and after (YYYY-MM-DD, "
           "optional)", "With a date the before/after contrasts run (this section, the trends before and after, the copper "
           "speciation); without one they are off.", "text", ResponseSpec, "split_date", block="period_split", gated=False),
    Option(("response", "split_date_basis"), "Before / after", "How the split date was chosen", "A date chosen where the series "
           "changes most makes the before/after p values optimistic: the results say so.", "choice", ResponseSpec,
           "split_date_basis", block="period_split",
           choices={None: "Not declared",
                    "estimated_from_this_series": "Estimated from this same series",
                    "external": "Known beforehand, independent of these data (an event, a change of method)"}),
    Option(("response", "source", "control_columns"), "Before / after", "Columns of the negative controls", "Only if each row "
           "of your file is one assay and some columns hold the result of the negative control of that same assay (organisms in "
           "clean water, without the contaminant), e.g. % malformed larvae in the control dishes. Do not choose replicates of the "
           "response, covariates or concentrations. The analysis checks whether the controls drift or jump over the years: a "
           "change suggests the method, the organisms or the laboratory changed, and that part of a trend of the response may "
           "come from it. It is a quality check of the assay, not a result about the environment. It needs at least "
           f"{negative_control.MIN_TRIALS} assays with a control.",
           "multiselect", ResponseCsvSourceSpec, "control_columns", block="negative_control", gated=False,
           term="Negative control"),
    Option(("response", "source", "control_label"), "Before / after", "What the controls measure (optional)", "Shown in the "
           "results, for example: malformed larvae.", "text", ResponseCsvSourceSpec, "control_label", block="negative_control",
           term="Negative control"),
    Option(("response", "source", "control_unit"), "Before / after", "Unit of the controls (optional)", "Shown in the results, "
           "for example: %.", "text", ResponseCsvSourceSpec, "control_unit", block="negative_control"),
    Option(("analysis", "breaks", "negative_control_qlr_trims"), "Before / after", "Share left out at each end when a break of "
           "the controls is looked for", "One test per value, separated by commas (for example 0.15, 0.2).", "numbers",
           BreaksSpec, "negative_control_qlr_trims", block="negative_control", term="Change point"),
    # Correlations
    Option(("analysis", "correlations", "response_presmoothing_months"), "Correlations", "Smoothing of the response before its "
           "decomposition (months)", "A centred moving average of this many months; none: the trend is already a 2×12 moving "
           "average.", "presmooth", CorrelationsSpec, "response_presmoothing_months", block="correlations",
           term="Correlation (Spearman's r)"),
    # Regime shift
    Option(("analysis", "breaks", "bootstrap"), "Regime shift", "Bootstrap draws of the change-point test", "Also used by the "
           "change point of the yearly heatwave series and of the negative controls; more draws are finer and slower.", "int",
           BreaksSpec, "bootstrap", block="changepoint", term="Change point"),
    Option(("response", "source", "tie_order"), "Regime shift", "Measurements with the same date", "How they are ordered when the "
           "measurements are read one after the other (change point of the measurements, negative controls).", "choice",
           ResponseCsvSourceSpec, "tie_order", block="changepoint",
           choices={"file_order": "In the order of the lines of the file",
                    "none": "No order: a sequence with repeated dates is not analysed"}),
    Option(("analysis", "thermal_dose", "threshold", "method"), "Heat dose", "Threshold of the thermal dose", "The temperature "
           "above which heat is accumulated.", "choice", None, None, block="thermal_legacy", term="Thermal dose",
           choices={"climatology_mmm": "From the site's climatology: the warmest month of the baseline (MMM) plus an offset",
                    "declared": "A value you declare (for example a threshold of the species), with its source"}),
    Option(("analysis", "thermal_dose", "threshold", "offset_degC"), "Heat dose", "Offset added to the MMM (°C)",
           "Moves the threshold of the site up or down.", "float", ThermalThresholdMMM, "offset_degC", block="thermal_legacy"),
    Option(("analysis", "thermal_dose", "threshold", "value_degC"), "Heat dose", "Declared threshold (°C)",
           "The threshold you declare.", "number_text", None, None, block="thermal_legacy"),
    Option(("analysis", "thermal_dose", "threshold", "source"), "Heat dose", "Source of the declared threshold",
           "Where the value comes from (a reference); shown with the results.", "text", None, None, block="thermal_legacy"),
    Option(("analysis", "thermal_dose", "windows_months"), "Heat dose", "Windows of the dose (months, whole years)",
           "The dose is summed over each of these trailing windows; two tests each. Separated by commas.", "ints",
           ThermalDoseSpec, "windows_months", block="thermal_legacy", term="Thermal dose"),
    Option(("analysis", "thermal_dose", "min_window_coverage"), "Heat dose", "Share of a window the daily temperature must "
           "cover", "Below it the dose of that month is missing.", "float", ThermalDoseSpec, "min_window_coverage",
           block="thermal_legacy"),
    Option(("analysis", "thermal_dose", "sensitivity_offsets_degC"), "Heat dose", "Thresholds tried around the chosen one "
           "(°C)", "Descriptive: the dose recomputed with the threshold moved by these amounts; 0 must be among them.", "numbers",
           ThermalDoseSpec, "sensitivity_offsets_degC", block="thermal_legacy"),
    Option(("response", "contaminant", "name"), "Chemistry", "Contaminant of the endpoint (optional)", "The substance the "
           "response is about, for example copper; the copper speciation needs it.", "text", None, None, block="cu_speciation",
           gated=False, term="Copper speciation"),
    Option(("response", "contaminant", "cas"), "Chemistry", "CAS number of the contaminant (optional)", "For example "
           f"{analyses.COPPER_CAS} for copper.", "text", None, None, block="cu_speciation", gated=False),
    Option(("response", "assay_water"), "Chemistry", "Water the assays were run in", "The copper speciation runs only with "
           "natural sea water of the site, whose pH is then the pH of the assays.", "choice", ResponseSpec, "assay_water",
           block="cu_speciation", term="Copper speciation",
           choices={None: "Not declared", "site_natural_seawater": "Natural sea water of the site",
                    "other_natural_seawater": "Natural sea water from elsewhere", "artificial_seawater": "Artificial sea water"}),
    # Forecast (the scenarios are added by `forecast_options`)
    Option(("analysis", "forecast"), "Forecast", "Project the response under scenarios that I declare", "Off by default: a "
           "projection conditional on your scenarios, not a prediction, with its skill on the past.", "checkbox", None, None,
           block="forecast", gated=False),
    Option(("analysis", "forecast", "exogenous"), "Forecast", "Variables the response is regressed on", "Among the variables of "
           "the study; each scenario gives a change per decade of each.", "multiselect", ForecastSpec, "exogenous",
           block="forecast"),
    Option(("analysis", "forecast", "training_start"), "Forecast", "First month of the training period (YYYY-MM-DD, optional)",
           "Empty: the split date when there is one, otherwise the first month of the data.", "text", ForecastSpec,
           "training_start", block="forecast"),
    Option(("analysis", "forecast", "horizon_years"), "Forecast", "Years projected", "At most half of the training period.",
           "int", ForecastSpec, "horizon_years", block="forecast"),
)
SCENARIOS_KEY = PREFIX + "forecast_scenarios"
ERRORS_KEY = "advanced_errors"          # in ctx.data: how many problems the last run showed (the box opens when there are)
STARTING_KEY = "advanced_starting"      # in ctx.data: the `starting` values the widgets were last drawn with
def app_split_caption(date: str) -> str:
    """What the option of the split date says in a demo, where the app fills it for the test series (`demo.split_note`)."""
    return f"Set by the app, for illustration: {date}, at {demo.SPLIT_RULE} (it is not an event). A date of yours replaces it."


COPPER_CONDITIONS = (
    f"It runs only when all of these hold: the contaminant is copper (CAS {analyses.COPPER_CAS}); the assays were run in natural "
    "sea water of the site; a lower value of the response is worse; its unit is a concentration (for example ug/L); the study "
    f"has pH and salinity (step 1) and a split date (Before / after). What it assumes: {analyses.CU_ALKALINITY_NOTE}.")
CONTROLS_CHOSEN = ("The control value of each assay is the mean of the chosen columns it has; an assay with none is left out.")
# PROVISIONAL, decided by the methodologist on 26/12 (ADR-0025): where Rscript is missing the DLNM options are off with this reason
R_MISSING = ("it needs R (≥ 4.4) with the packages dlnm and mgcv, which this server does not have; it runs when the app is "
             "installed on a computer that has them")


def _rscript() -> str | None:
    """Where Rscript is on this server (None: not there). Only whether it exists: the packages are checked by step 3."""
    return shutil.which("Rscript")


def forecast_options(exogenous, n: int) -> list[Option]:
    """The options of `n` scenarios, with a change per decade of each exogenous variable."""
    out = []
    for i in range(n):
        out.append(Option(("analysis", "forecast", "scenarios", i, "name"), "Forecast", f"Scenario {i + 1}: name",
                          "A short name for the results.", "text", None, None, block="forecast"))
        out.append(Option(("analysis", "forecast", "scenarios", i, "source"), "Forecast", f"Scenario {i + 1}: source of the rates",
                          "Where the rates come from (a publication, a projection, a choice).", "text", None, None, block="forecast"))
        for cid in exogenous:
            v = catalog.get(cid)
            out.append(Option(("analysis", "forecast", "scenarios", i, "deltas_per_decade", cid), "Forecast",
                              f"Scenario {i + 1}: change of {v.label} per decade"
                              + (f" ({unit_text(v.unit_analysis)})" if unit_text(v.unit_analysis) else ""),
                              "From the recent monthly climatology of the variable.", "number_text", None, None, block="forecast"))
    return out


# ── defaults, ranges, words ──────────────────────────────────────────────────────────────────────────────────────────────────

def default_of(opt: Option):
    """The specification's default of an option (None when the field has none or is required)."""
    if opt.path == ("analysis", "thermal_dose", "threshold", "method"):
        return AnalysisSpec().thermal_dose.threshold.method
    if opt.path == ("analysis", "forecast"):
        return AnalysisSpec().forecast is not None
    if opt.model is None:
        return None
    d = opt.model.model_fields[opt.field].get_default(call_default_factory=True)
    if d is PydanticUndefined:
        return None
    if opt.index is not None:
        return None if d is None else d[opt.index]
    return d


def accepted(opt: Option) -> str:
    """The range the specification accepts, in words, from the field's constraints ('' when it states none)."""
    if opt.model is None or opt.kind not in ("int", "float"):
        return ""
    lo = hi = None
    for m in opt.model.model_fields[opt.field].metadata:
        if isinstance(m, annotated_types.Ge):
            lo = m.ge
        elif isinstance(m, annotated_types.Le):
            hi = m.le
    if lo is not None and hi is not None:
        return f"Accepted: {lo:g} to {hi:g}."
    if lo is not None:
        return f"Accepted: {lo:g} or more."
    return ""


def _words(opt: Option, value) -> str:
    if opt.kind in ("choice", "season", "start_month", "presmooth"):
        return _to_widget(opt, value)
    if opt.kind == "checkbox":
        return "on" if value else "off"
    if value is None or value == []:
        return "none"
    if isinstance(value, list):
        return ", ".join(f"{x:g}" for x in value)
    return f"{value:g}" if isinstance(value, (int, float)) else str(value)


def label_text(opt: Option) -> str:
    """The label, with the default after it when it is short enough to read there (otherwise it is in the help)."""
    d = default_of(opt)
    words = _words(opt, d)
    return f"{opt.label} · default {words}" if d is not None and opt.kind != "checkbox" and len(words) <= 20 else opt.label


def help_text(opt: Option) -> str:
    out = f"{opt.help} Default: {_words(opt, default_of(opt))}."
    if a := accepted(opt):
        out += f" {a}"
    if opt.term:
        out += f" Glossary: {opt.term}."
    return out


# ── widget values <-> study values ───────────────────────────────────────────────────────────────────────────────────────────

class _Bad(ValueError):
    pass


def _presmooth_choices() -> list:
    f = CorrelationsSpec.model_fields["response_presmoothing_months"]
    lo = next(m.ge for m in f.metadata if isinstance(m, annotated_types.Ge))
    hi = next(m.le for m in f.metadata if isinstance(m, annotated_types.Le))
    return [None, *range(lo, hi + 1)]


def _options_words(opt: Option) -> list[str]:
    if opt.kind == "choice":
        return list(opt.choices.values())
    if opt.kind == "season":
        return [FROM_CLIMATOLOGY] + [", ".join(MONTHS[(m - 1 + k) % 12] for k in range(3)) for m in range(1, 13)]
    if opt.kind == "start_month":
        return [FROM_WARM_SEASON, *MONTHS]
    if opt.kind == "presmooth":
        return ["None" if v is None else f"{v} months" for v in _presmooth_choices()]
    raise ValueError(opt.kind)


def _to_widget(opt: Option, value):
    """What the widget holds for a value of the study."""
    k = opt.kind
    if k == "choice":
        return opt.choices[value]
    if k == "season":
        return _options_words(opt)[0 if value is None else value[0]]
    if k == "start_month":
        return _options_words(opt)[0 if value is None else value]
    if k == "presmooth":
        return _options_words(opt)[_presmooth_choices().index(value)]
    if k in ("text", "number_text", "int_text"):
        return "" if value is None else (format(value, ".15g") if isinstance(value, float) else str(value))
    if k in ("numbers", "ints"):
        return ", ".join(format(x, ".15g") for x in value)
    if k == "multiselect":
        return list(value or [])
    if k == "checkbox":
        return bool(value)
    return value


def _from_widget(opt: Option, w):
    """The value of the study for what the widget holds; _Bad with the reason when it is not a value."""
    k = opt.kind
    if k == "choice":
        return next(v for v, words in opt.choices.items() if words == w)
    if k == "season":
        i = _options_words(opt).index(w)
        return None if i == 0 else [(i - 1 + j) % 12 + 1 for j in range(3)]
    if k == "start_month":
        i = _options_words(opt).index(w)
        return None if i == 0 else i
    if k == "presmooth":
        return _presmooth_choices()[_options_words(opt).index(w)]
    if k == "text":
        return (w or "").strip() or None
    if k in ("number_text", "int_text"):
        t = (w or "").strip()
        if not t:
            return None
        if k == "number_text" and "," in t:
            raise _Bad("Use a point for the decimals (for example 24.5).")
        v = _number(t, whole=k == "int_text")
        if v is None:
            raise _Bad("Write a number." if k == "number_text" else "Write a whole number (a year).")
        return v
    if k == "multiselect":
        return list(w or []) or None
    if k in ("numbers", "ints"):
        out = [_number(x.strip(), whole=k == "ints") for x in (w or "").split(",") if x.strip()]
        if None in out:
            raise _Bad("Write numbers separated by commas" + (" (whole numbers)." if k == "ints" else ", with a point for "
                                                              "the decimals."))
        return out
    return w


def _number(t: str, *, whole: bool):
    """A finite number written plainly (digits, a point, an exponent), or None."""
    if not (_INT if whole else _FLOAT).fullmatch(t):
        return None
    v = int(t) if whole else float(t)
    return v if whole or math.isfinite(v) else None


def _key(path) -> str:
    return PREFIX + ".".join(str(p) for p in path)


def _get(raw: dict, path):
    node = (raw.get("analysis") or {}) if path[0] == "analysis" else raw["responses"][0]
    for p in path[1:]:
        if isinstance(p, int):
            if not isinstance(node, list) or p >= len(node):
                raise KeyError(p)
        elif not isinstance(node, dict) or p not in node:
            raise KeyError(p)
        node = node[p]
    return node


def _set(ov: dict, path, value) -> None:
    node = ov.setdefault(path[0], {})
    for p, nxt in zip(path[1:-1], path[2:]):
        if isinstance(p, int):
            while len(node) <= p:
                node.append({})
            node = node[p]
        else:
            node = node.setdefault(p, [] if isinstance(nxt, int) else {})
    last = path[-1]
    if isinstance(last, int):
        while len(node) <= last:
            node.append(None)
    node[last] = value


def values_from_study(raw: dict) -> dict:
    """The widget values (by key) of a study file written by step 2: what re-entering the step shows. A choice the study does
    not write is left out (its widget starts from the default)."""
    out = {}
    try:
        forecast = (raw.get("analysis") or {}).get("forecast")
    except AttributeError:
        return out
    exogenous = (forecast or {}).get("exogenous") or []
    n = len((forecast or {}).get("scenarios") or []) or 1
    for opt in [*OPTIONS, *forecast_options(exogenous, n)]:
        if opt.path == ("analysis", "forecast"):
            out[_key(opt.path)] = forecast is not None
            continue
        try:
            value = _get(raw, opt.path[:-1] if opt.index is not None else opt.path)
        except (KeyError, IndexError, TypeError):
            continue
        if opt.index is not None:
            value = value[opt.index]
        out[_key(opt.path)] = _to_widget(opt, value)
    if forecast is not None:
        out[SCENARIOS_KEY] = n
    return out


def _differs(opt: Option, value, starting: dict | None = None) -> bool:
    d = (starting or {}).get(opt.path, default_of(opt))
    if opt.kind in ("numbers", "ints") and value is not None and d is not None:
        return sorted(value) != sorted(d)
    return value != d


def overrides(options, values: dict, enabled, starting: dict | None = None) -> dict:
    """The part of the study the options change: {"analysis": {...}, "response": {...}}, with only the values that differ from
    the default, of the options that are enabled. `values`: the study value of each option, by path; `starting`: values, by
    path, that the study already holds in place of the default (written by the app before the options are applied)."""
    ov: dict = {}
    on = {o.path for o in options if enabled(o)}
    by_path = {o.path: o for o in options}
    pairs: dict = {}
    for o in options:
        if o.path not in on or o.path not in values:
            continue
        v = values[o.path]
        if o.index is not None:
            pairs.setdefault(o.path[:-1], {})[o.index] = (o, v)
        elif o.path[:3] == ("analysis", "thermal_dose", "threshold") or o.path == ("analysis", "forecast"):
            continue
        elif o.path[:2] == ("analysis", "forecast"):     # written whole when asked for: its required parts too
            if values.get(("analysis", "forecast")) and v is not None and (o.model is None or o.field == "exogenous"
                                                                           or _differs(o, v)):
                _set(ov, o.path, v)
        elif _differs(o, v, starting):
            _set(ov, o.path, v)
    for path, items in pairs.items():
        vs = [items[i][1] for i in sorted(items)]
        if any(_differs(o, v) for o, v in items.values()) and all(v is not None for v in vs):
            _set(ov, path, vs)
    method_path = ("analysis", "thermal_dose", "threshold", "method")
    if method_path in on:
        method = values.get(method_path)
        offset = values.get(("analysis", "thermal_dose", "threshold", "offset_degC"))
        if method == "declared":
            t = {"method": "declared"}
            for name in ("value_degC", "source"):
                if (v := values.get(("analysis", "thermal_dose", "threshold", name))) is not None:
                    t[name] = v
            _set(ov, method_path[:-1], t)
        elif offset is not None and offset != default_of(by_path[("analysis", "thermal_dose", "threshold", "offset_degC")]):
            _set(ov, method_path[:-1], {"method": method, "offset_degC": offset})
    if ("analysis", "forecast") in on and values.get(("analysis", "forecast")):
        ov.setdefault("analysis", {}).setdefault("forecast", {})
    return ov


def apply(study: dict, ov: dict) -> dict:
    """The study with the overrides merged in (a new dict; the response is the first)."""
    out = copy.deepcopy(study)

    def merge(into: dict, new: dict):
        for k, v in new.items():
            if isinstance(v, dict) and isinstance(into.get(k), dict):
                merge(into[k], v)
            else:
                into[k] = copy.deepcopy(v)

    if ov.get("analysis"):
        merge(out.setdefault("analysis", {}), ov["analysis"])
    if ov.get("response"):
        merge(out["responses"][0], ov["response"])
    return out


def _location(loc: tuple) -> tuple:
    loc = tuple(p for p in loc if p not in _TAGS)
    if loc[:2] == ("responses", 0):
        return ("response",) + loc[2:]
    return loc


def place_errors(options, error: ValidationError) -> dict:
    """{path of the option (or None for the page): [messages]} from the specification's errors."""
    out: dict = {}
    for e in error.errors():
        loc = _location(tuple(e["loc"]))
        msg = e["msg"].removeprefix("Value error, ")
        msg = "This is needed." if msg == "Field required" else msg
        best = next((o for o in options if loc and o.path[:len(loc)] == loc), None)     # the option itself, or the first under it
        if best is None:
            for o in options:                                                          # or the one it is part of
                if loc[:len(o.path)] == o.path and (best is None or len(o.path) > len(best.path)):
                    best = o
        out.setdefault(best.path if best else None, []).append(msg)
    return out


# ── the interface ────────────────────────────────────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Advanced:
    overrides: dict
    errors: int                 # how many problems are shown

    @property
    def key(self) -> str:
        return json.dumps(self.overrides, sort_keys=True, default=str)


def _stored(ctx) -> dict:
    stored = ctx.data.get(VALUES_KEY)
    if stored is not None:
        return stored
    from . import step_response              # step_response imports this module: read at call time
    path = Path(ctx.workdir) / step_response.STUDY_DIR / "study.yaml"
    if path.is_file():
        try:
            return values_from_study(yaml.safe_load(path.read_text()) or {})
        except (yaml.YAMLError, OSError):
            return {}
    return {}


def _widget(opt: Option, stored: dict, disabled: bool, choices=None, starting: dict | None = None):
    key = _key(opt.path)
    if key not in st.session_state:
        st.session_state[key] = stored.get(key, _to_widget(opt, (starting or {}).get(opt.path, default_of(opt))))
    k, label, helptext = opt.kind, label_text(opt), help_text(opt)
    if k == "int":
        return st.number_input(label, step=1, key=key, help=helptext, disabled=disabled)
    if k == "float":
        return st.number_input(label, step=0.01, format="%.3f", key=key, help=helptext, disabled=disabled)
    if k in ("choice", "season", "start_month", "presmooth"):
        return st.selectbox(label, _options_words(opt), key=key, help=helptext, disabled=disabled)
    if k == "multiselect":
        options = list(choices or [])
        if disabled:                        # kept as they are, greyed out: they come back when the option is on again
            options += [v for v in st.session_state[key] if v not in options]
        else:
            st.session_state[key] = [v for v in st.session_state[key] if v in options]
        return st.multiselect(label, options, key=key, help=helptext, disabled=disabled,
                              format_func=(lambda i: catalog.get(i).label) if opt.path[:2] == ("analysis", "forecast") else str)
    if k == "checkbox":
        return st.checkbox(label, key=key, help=helptext, disabled=disabled)
    return st.text_input(label, key=key, help=helptext, disabled=disabled)


def _follow_starting(ctx, stored: dict, starting: dict) -> None:
    """A widget the user left at the value it started from follows a new starting value (the test series and the upload of
    step 2 start from different values; the demo's date follows the lag): the app's date is never kept as if the user had typed
    it. A value the user changed stays. Before any widget is drawn."""
    previous = ctx.data.get(STARTING_KEY) or {}
    by_path = {o.path: o for o in OPTIONS}
    for path in set(previous) | set(starting):
        opt, key = by_path[path], _key(path)
        old = _to_widget(opt, previous.get(path, default_of(opt)))
        new = _to_widget(opt, starting.get(path, default_of(opt)))
        if old != new and st.session_state.get(key, stored.get(key, old)) == old:
            st.session_state[key] = stored[key] = new
    ctx.data[STARTING_KEY] = dict(starting)


def _show(slot, messages) -> None:
    with slot.container():
        for m in messages:
            st.error("Not accepted:", icon="⚠️")
            st.code(m, language=None)            # a message can quote a typed value: as code, never as Markdown


def render(ctx, base_study: dict, *, granularity: str | None, columns: list[str] | None, response: dict | None = None,
           known_lag: int | None = None, starting: dict | None = None, column_check=None) -> Advanced:
    """The folded options of step 2, below the questions and above the button that builds the study. `base_study`: the study
    step 2 would write without them (its response may be a stand-in: only the options are checked here); `granularity`: what a
    row of the response holds (None while unanswered); `columns`: the columns of the uploaded file that may hold the controls
    (None for the test series); `response`: the answers that the copper speciation checks (`adverse_direction`, `unit`), when
    given; `known_lag`: the lag of the test series; `starting`: values, by path, that the study step 2 writes already holds in
    place of the specification's default (the demo's split date): the widgets start from them and only a change is written;
    `column_check`: for a column of the uploaded file, the first cell the reader would refuse as a number, or None (None
    while the decimal separator is unanswered)."""
    stored = dict(_stored(ctx))
    starting = starting or {}
    _follow_starting(ctx, stored, starting)
    st_get = lambda opt: st.session_state.get(_key(opt.path), stored.get(_key(opt.path),
                                                                          _to_widget(opt, starting.get(opt.path, default_of(opt)))))
    by_path = {o.path: o for o in OPTIONS}
    listed = [e["catalog_id"] for e in base_study.get("environment", [])]
    candidates = [i for i in listed if i not in analyses.IN_DATASET_ONLY]
    # what turns analyses on, as the widgets hold it now (the value of the last interaction)
    split_on = bool((st_get(by_path[("response", "split_date")]) or "").strip())
    controls = [c for c in st_get(by_path[("response", "source", "control_columns")]) if c in (columns or [])]
    name = (st_get(by_path[("response", "contaminant", "name")]) or "").strip()
    cas = (st_get(by_path[("response", "contaminant", "cas")]) or "").strip()
    contaminant = "copper" if cas == analyses.COPPER_CAS else (name or None)
    forecast_on = bool(st_get(by_path[("analysis", "forecast")])) and bool(candidates)
    states = {s["id"]: s for s in analyses.evaluate(
        listed=listed, granularity=granularity, controls=bool(controls), split_date=split_on, contaminant=contaminant,
        r_available=_rscript() is not None, declared={"forecast"} if forecast_on else set())}
    said_as = lambda reasons: [R_MISSING if r == analyses.R_REASON else r for r in reasons
                               if r != analyses.DECLARED_REASON.format("forecast")]
    exogenous = [i for i in st_get(by_path[("analysis", "forecast", "exogenous")]) if i in candidates]
    if SCENARIOS_KEY not in st.session_state:
        st.session_state[SCENARIOS_KEY] = int(stored.get(SCENARIOS_KEY, 1))
    options = [*OPTIONS, *forecast_options(exogenous, int(st.session_state[SCENARIOS_KEY]))]
    method = _from_widget(by_path[("analysis", "thermal_dose", "threshold", "method")],
                          st_get(by_path[("analysis", "thermal_dose", "threshold", "method")]))

    def off_reasons(opt: Option) -> list[str] | None:
        """Why an option is disabled (None: it is enabled)."""
        if opt.path == ("response", "source", "control_columns"):
            if columns is None:
                return ["the test series has no negative controls"]
            if granularity != "per_trial":
                return ["the controls are read on each measurement: it needs one row per measurement"]
            return None
        if opt.path == ("analysis", "forecast"):
            return None if candidates else ["the study has no variable to regress the response on"]
        if opt.block and opt.gated and states[opt.block]["status"] != "runs":
            return said_as(states[opt.block]["reasons"])
        if opt.path[-1] == "offset_degC" and method != "climatology_mmm":
            return []
        if opt.path[-1] in ("value_degC", "source") and opt.path[1] == "thermal_dose" and method != "declared":
            return []
        return None

    values, problems, slots = {}, {}, {}
    sections = [GENERAL] + [s for s in panels.SECTIONS if any(o.section == s for o in options)]
    with st.expander(EXPANDER, expanded=bool(ctx.data.get(ERRORS_KEY))):      # open when the last run left an error in it
        st.caption("Each option says what it changes in the results and its default. An option of an analysis that is off for "
                   "this study is greyed out, with the reason, and is not written into the study; only the options you change "
                   "are written.")
        top = st.empty()
        for tab, section in zip(st.tabs(sections), sections):
            with tab:
                block = object()
                for opt in [o for o in options if o.section == section]:
                    reasons = off_reasons(opt)
                    if opt.block != block:
                        block = opt.block
                        if block:
                            st.markdown(f"**{analyses.get(block).label}**")
                            said = said_as(states[block]["reasons"])
                            if states[block]["status"] != "runs" and said:
                                st.caption("Off for this study: " + "; ".join(said) + ".")
                            if block == "dlnm" and states[block]["status"] == "runs":
                                st.caption("It runs only on a server with R and the packages dlnm and mgcv; step 3 says "
                                           "whether it ran.")
                            if block == "cu_speciation":
                                st.caption(COPPER_CONDITIONS)
                                if response and response.get("adverse_direction") and response.get("unit"):
                                    water = _from_widget(by_path[("response", "assay_water")],
                                                         st_get(by_path[("response", "assay_water")]))
                                    missing = cu_speciation.conditions(types.SimpleNamespace(**response, assay_water=water))
                                    if missing:
                                        st.caption("With your answers it would not run: " + "; ".join(missing) + ".")
                    if opt.path[:3] == ("analysis", "forecast", "scenarios") and opt.path[-1] == "name":
                        if opt.path[3] == 0:
                            st.selectbox("Number of scenarios", list(range(1, MAX_SCENARIOS + 1)), key=SCENARIOS_KEY,
                                         disabled=not forecast_on, help="Persistence and trend continuation are always added "
                                         "as references.")
                    if opt.path == ("analysis", "forecast", "exogenous"):
                        w = _widget(opt, stored, reasons is not None, choices=candidates, starting=starting)
                    else:
                        w = _widget(opt, stored, reasons is not None, choices=columns, starting=starting)
                    stored[_key(opt.path)] = w
                    if (opt.path == ("response", "split_date") and starting.get(opt.path)
                            and w == _to_widget(opt, starting[opt.path])):     # only while the date shown is the app's
                        st.caption(app_split_caption(starting[opt.path]))
                    if not opt.gated and reasons:
                        st.caption("Not available: " + "; ".join(reasons) + ".")
                    slots[opt.path] = st.empty()
                    if reasons is not None:
                        continue
                    try:
                        values[opt.path] = _from_widget(opt, w)
                    except _Bad as e:
                        problems.setdefault(opt.path, []).append(str(e))
                    if opt.path == ("response", "source", "control_columns") and values.get(opt.path):
                        st.caption(CONTROLS_CHOSEN)
                        for c in values[opt.path] if column_check else []:
                            bad = column_check(c)
                            if bad:
                                problems.setdefault(opt.path, []).append(f"Column {c!r} is not numeric: {bad}.")
                    _own_checks(opt, values, problems)
                    if opt.path == ("analysis", "max_lag_months") and known_lag and isinstance(w, int) and w < known_lag:
                        st.warning(f"The longest lag tested ({w}) is below the known lag of the test series ({known_lag}): "
                                   "step 3 cannot find it.")
    stored[SCENARIOS_KEY] = int(st.session_state[SCENARIOS_KEY])
    ctx.data[VALUES_KEY] = stored
    enabled = lambda o: off_reasons(o) is None
    first, last = ("analysis", "annual", "years", 0), ("analysis", "annual", "years", 1)
    if first in values and last in values and (values[first] is None) != (values[last] is None):     # the years come together
        problems.setdefault(first if values[first] is None else last, []).append("Give both the first and the last year, or neither.")
    ov = overrides(options, values, enabled, starting)
    try:
        StudySpec.model_validate(apply(base_study, ov))
    except ValidationError as e:
        for path, msgs in place_errors([o for o in options if enabled(o)], e).items():
            problems.setdefault(path, []).extend(msgs)
    by_path_all = {o.path: o for o in options}
    named = [f"{by_path_all[p].section} › {by_path_all[p].label}" for p in problems if p in slots]
    with top.container():
        if named:
            st.error("Not accepted, see under each: " + "; ".join(named) + ".", icon="⚠️")
        if problems.get(None):
            _show(st.empty(), problems[None])
    for path, msgs in problems.items():
        if path in slots:
            _show(slots[path], msgs)
    ctx.data[ERRORS_KEY] = sum(len(m) for m in problems.values())
    return Advanced(ov, ctx.data[ERRORS_KEY])


def _own_checks(opt: Option, values: dict, problems: dict) -> None:
    """What the app adds to the specification for the names the user types: plain characters only, as the name and the unit of
    the response in step 2 (the sources of a threshold or of a scenario are limited by the specification and shown as plain
    text by their panels)."""
    from . import step_response              # step_response imports this module: its patterns are read at call time
    v, last = values.get(opt.path), opt.path[-1]
    if opt.path in values and v is None and opt.path[-2:-1] == ("deltas_per_decade",):
        problems.setdefault(opt.path, []).append("Write the change per decade (0 for no change).")
    if not isinstance(v, str):
        return
    if last == "cas" and not _CAS.fullmatch(v):
        problems.setdefault(opt.path, []).append(f"A CAS number is written like {analyses.COPPER_CAS}.")
    elif last in ("name", "control_label") and not step_response._LABEL.fullmatch(v):
        problems.setdefault(opt.path, []).append("Use letters, digits, spaces and . , ' ( ) - only, up to 60 characters.")
    elif last == "control_unit" and not step_response._UNIT.fullmatch(v):
        problems.setdefault(opt.path, []).append("Use letters, digits, spaces and / . ^ % ( ) * - µ only, up to 30 characters.")
