"""What an analysis of the generic engine receives (milestone M1.9): the dataset of one study, shaped as the pipeline's
analyses read it, and the study's own declarations. Nothing here reads data/, results/ or the study `common` loaded at
import: every value comes from the dataset builder (`dataset_builder.build_dataset`) and from the study file.

`frames_from_dataset` gives the same columns as `common.load_data` (df_full, df_real, events, monthly): the monthly table
with the temperature, the monthly variables the study lists (under their catalogue column), the response, its imputation
flag and interval, and the monthly heatwave metrics. Two differences from Livorno's loader, both on purpose:

- the response is filled only as the study declares (`imputation`), never by default: a month without a measurement stays
  missing in `full` unless the study says otherwise;
- the heatwave metrics of a month the dataset left out (a month with a missing SST day) stay missing, never 0.

An analysis of the engine is a function `run_in_study(run: StudyRun) -> AnalysisOutcome` in its module: it writes its files
into `run.out` and returns their names, the number of tests it performed, and the notes the page shows. It raises an
`AnalysisNotApplicable` when the data of this study cannot carry it (for example too few months), with the reason.
"""
from __future__ import annotations

import calendar
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import analyses, catalog

MHW_METRICS = ("mhw_days", "mhw_peak_intensity", "mhw_cum_intensity")
# Their names in words, for every text that says them (the notes of the engine, the panels through panels.theme).
MHW_METRIC_NAMES = {"mhw_peak_intensity": "Heatwave peak intensity", "mhw_days": "Heatwave days",
                    "mhw_cum_intensity": "Heatwave cumulative intensity"}
MHW_SHOWN = ("mhw_peak_intensity", "mhw_days")      # the two monthly metrics the descriptive analyses set beside the series
RESPONSE, IMPUTED = "response", "response_imputed"


class AnalysisNotApplicable(Exception):
    """The data of this study cannot carry the analysis; the message says why. Raised before any file is written."""


@dataclass(frozen=True)
class StudyFrames:
    full: pd.DataFrame          # every month of the grid
    real: pd.DataFrame          # the months with a real measurement of the response
    events: pd.DataFrame        # the heatwave catalogue (one row per event)
    mhw_monthly: pd.DataFrame
    mhw_annual: pd.DataFrame
    sst_daily: pd.DataFrame     # Datetime, Temperature
    variables: tuple[str, ...]  # the environmental columns of `full`, temperature first


@dataclass(frozen=True)
class StudyRun:
    spec: object                # the loaded study (study_spec.StudySpec, format 2)
    frames: StudyFrames
    out: Path
    observations: pd.DataFrame | None = None  # one row per line of the response file (response_csv.ResponseData.observations)

    @property
    def response(self):
        return self.spec.responses[0]

    @property
    def adverse_sign(self) -> int:
        return adverse_sign(self.response.adverse_direction)

    @property
    def seed(self) -> int:
        return self.spec.analysis.seed

    @property
    def year_start(self) -> tuple[int, str]:
        """The first month of the heatwave year of this study and why (`heatwave_year_start`)."""
        return heatwave_year_start(self.spec, self.frames.full)


# The kind of a note an analysis writes, declared where the note is written (never read from its words): "data" (what the data
# of this study did not allow, or a value that is approximate), "assumption" (what the analysis assumes that may not hold),
# "exploratory" (a result picked among many on the same data) are shown with the panel; "provenance" (how the result was made)
# goes under its technical notes.
NOTE_KINDS = ("data", "assumption", "exploratory", "provenance")
SHOWN_NOTE_KINDS = ("data", "assumption", "exploratory")


class Note(str):
    """A note of an analysis with its kind (one of NOTE_KINDS): a string, so that it is written to analyses.json as one."""
    kind: str

    def __new__(cls, text: str, kind: str):
        if kind not in NOTE_KINDS:
            raise ValueError(f"unknown kind of note {kind!r}; the kinds are {NOTE_KINDS}")
        note = super().__new__(cls, text)
        note.kind = kind
        return note


def note_kind(note: str) -> str:
    """The kind of a note: the one it was written with, "provenance" for a plain string."""
    return getattr(note, "kind", "provenance")


@dataclass
class AnalysisOutcome:
    files: list[str]
    tests: int | None = None    # tests performed (None: the analysis is descriptive and tests nothing)
    notes: list[str] = field(default_factory=list)      # plain strings are of kind "provenance"; see Note


def frames_from_dataset(ds, sst_daily: pd.DataFrame) -> StudyFrames:
    """The frames of one study from its dataset (`dataset_builder.Dataset`) and the daily SST it was built from."""
    monthly = ds.monthly.copy()
    metrics = ds.mhw_monthly[["Datetime", *MHW_METRICS]] if not ds.mhw_monthly.empty else pd.DataFrame(columns=["Datetime", *MHW_METRICS])
    full = monthly.merge(metrics, on="Datetime", how="left")
    full[IMPUTED] = full[IMPUTED].astype(bool)
    real = full[~full[IMPUTED] & full[RESPONSE].notna()].reset_index(drop=True)
    unread = {catalog.get(i).column for i in analyses.IN_DATASET_ONLY}      # in the dataset, read by no analysis (ADR-0022)
    variables = tuple(c for c in monthly.columns
                      if c not in ("Datetime", RESPONSE, IMPUTED) and not c.startswith("response_") and c not in unread)
    sst = sst_daily[["Datetime", "Temperature"]].copy()
    sst["Datetime"] = pd.to_datetime(sst["Datetime"])
    return StudyFrames(full=full, real=real, events=ds.mhw_events.copy(), mhw_monthly=ds.mhw_monthly.copy(),
                       mhw_annual=ds.mhw_annual.copy(), sst_daily=sst, variables=variables)


# --- shared rules of the engine (ADR-0025, PROVISIONAL) ----------------------------------------------------------------

def adverse_sign(adverse_direction: str) -> int:
    """-1 when a lower response is worse, +1 when a higher one is: every "expected sign", "worse", "decline" goes through it.
    No analysis of the engine assumes that lower is worse."""
    if adverse_direction not in ("decrease", "increase"):
        raise ValueError(f"unknown adverse direction {adverse_direction!r}")
    return -1 if adverse_direction == "decrease" else 1


def longest_contiguous_run(frame: pd.DataFrame, columns) -> pd.DataFrame:
    """The longest run of consecutive months (rows of a monthly frame with `Datetime`) where every column in `columns` has a
    value; the earliest one when two are as long. For a method that needs a continuous series: nothing is filled, the run is
    used and said (its first and last month, its length). Empty when no month has every value."""
    ok = frame[list(columns)].notna().all(axis=1).to_numpy()
    dates = pd.DatetimeIndex(frame["Datetime"])
    index = dates.year * 12 + dates.month             # a month number: consecutive months differ by 1
    best, start = (0, 0), None
    for i, good in enumerate(ok):
        if not good:
            start = None
            continue
        if start is None or index[i] - index[i - 1] != 1:
            start = i
        if i + 1 - start > best[1] - best[0]:
            best = (start, i + 1)
    return frame.iloc[best[0]:best[1]].reset_index(drop=True)


ANNUAL_COUNTS = ("event_count", "total_mhw_days", "cum_intensity_sum")

# The heatwave year (methodologist, 26/12, PROVISIONAL; ADR-0026): the annual analyses of the engine count a year from January,
# unless the single warmest month of the baseline's monthly climatology falls in November to April: then from July, so that a
# summer across the turn of the year is not split. A declared warm season does not move it; `year_start_month` does.
SUMMER_START_MONTH = 7
JULY_START_WARMEST = (11, 12, 1, 2, 3, 4)
YEAR_START_DECLARED, YEAR_START_DERIVED = "declared", "derived from the warmest month"


def _baseline(spec) -> tuple[int, int]:
    return spec.mhw_climatology.baseline_start_year, spec.mhw_climatology.baseline_end_year


def warmest_month(spec, full: pd.DataFrame) -> int:
    """The calendar month (1-12) with the highest mean monthly temperature over the baseline years (the climatology of
    `mhw_robustness.warmest_months`); the first one on a tie."""
    from .mhw_robustness import monthly_climatology
    return int(np.nanargmax(monthly_climatology(full, _baseline(spec)).to_numpy(float))) + 1


def heatwave_year_start(spec, full: pd.DataFrame) -> tuple[int, str]:
    """The first month of the heatwave year and its basis: `analysis.annual.year_start_month` when the study declares it;
    otherwise July when the warmest month of the baseline's monthly climatology (`warmest_month`) is November to April, January
    when it is not. A declared warm season (`analysis.mhw_lags.warm_season_months`) does not enter the rule."""
    declared = spec.analysis.annual.year_start_month
    if declared is not None:
        return declared, YEAR_START_DECLARED
    return (SUMMER_START_MONTH if warmest_month(spec, full) in JULY_START_WARMEST else 1), YEAR_START_DERIVED


def heatwave_year(dates, start_month: int) -> pd.Series:
    """The heatwave year of each date: the calendar year of the last start month on or before it (the year it starts in)."""
    d = pd.Series(pd.to_datetime(dates))
    year = d.dt.year
    return year - (d.dt.month < start_month).astype(year.dtype)


def year_label(year: int, start_month: int) -> str:
    """How a heatwave year is written: its start year, as "2004–05" when it does not start in January."""
    return str(year) if start_month == 1 else f"{year}–{(year + 1) % 100:02d}"


def year_note(run) -> list[Note]:
    """The note of an annual analysis whose year does not start in January: the months of its year and why; none otherwise."""
    start, basis = run.year_start
    if start == 1:
        return []
    first, last = calendar.month_name[start], calendar.month_name[(start - 2) % 12 + 1]
    if basis == YEAR_START_DECLARED:
        why = "as the study declares (advanced option “First month of the year of the yearly analyses”)"
    else:
        b = _baseline(run.spec)
        why = (f"because the warmest month of the {b[0]}–{b[1]} climatology is "
               f"{calendar.month_name[warmest_month(run.spec, run.frames.full)]}")
    return [Note(f"its years run from {first} to {last}, each named by the year it starts in ({year_label(2004, start)} is "
                 f"{first} 2004 to {last} 2005), {why}", "assumption")]


def annual_by_heatwave_year(events: pd.DataFrame, start_month: int) -> pd.DataFrame:
    """The annual heatwave table of the pipeline (`mhw_detection.to_annual`, unchanged) with each event counted in the heatwave
    year of its start day; empty without events."""
    if events.empty:
        return pd.DataFrame()
    from .mhw_detection import to_annual
    return to_annual(events.assign(year=heatwave_year(events["start_date"], start_month).to_numpy()).to_dict("records"))


def complete_years(mhw_annual: pd.DataFrame, sst_daily: pd.DataFrame, start_month: int = 1) -> pd.DataFrame:
    """The annual heatwave table on the years the daily SST covers in full, from the first to the last such year, with 0
    events, 0 days and 0 cumulative intensity in a complete year without any event (a quiet year is a value, not a gap); the
    per-event statistics (mean duration, intensities) of such a year are missing, whatever the annual table says (the
    pipeline's `to_annual` writes 0 for a quiet year between two eventful ones). A year counts as complete when every one of
    its days has a temperature, the year running from `start_month` (heatwave year, labelled by the year it starts in) to
    the month before; a partial year is left out."""
    days = pd.to_datetime(sst_daily.dropna(subset=["Temperature"])["Datetime"])
    covered = heatwave_year(days, start_month).value_counts()

    def length(y: int) -> int:
        return (pd.Timestamp(year=y + 1, month=start_month, day=1) - pd.Timestamp(year=y, month=start_month, day=1)).days

    full = sorted(int(y) for y, n in covered.items() if n == length(int(y)))
    if not full:
        return pd.DataFrame(columns=["year", *ANNUAL_COUNTS])
    grid = pd.DataFrame({"year": range(full[0], full[-1] + 1)})
    grid = grid[grid["year"].isin(full)]
    if "year" not in mhw_annual.columns:      # a study without any event: an annual table without columns
        mhw_annual = pd.DataFrame({"year": pd.Series(dtype=int), **{c: pd.Series(dtype=float) for c in ANNUAL_COUNTS}})
    table = mhw_annual.drop(columns=[c for c in ("sst_days", "days_in_year") if c in mhw_annual.columns])
    out = grid.merge(table, on="year", how="left")
    for c in ANNUAL_COUNTS:
        if c in out.columns:
            out[c] = out[c].fillna(0)
    quiet = out["event_count"] == 0 if "event_count" in out.columns else pd.Series(False, index=out.index)
    for c in out.columns:
        if c != "year" and c not in ANNUAL_COUNTS:
            out.loc[quiet, c] = float("nan")
    return out.reset_index(drop=True)


def min_detectable_r(n: int, alpha: float = 0.05, power: float = 0.8) -> float | None:
    """The smallest |r| a two-sided test on n pairs detects with the given power (Fisher z); None below 4 pairs. Said next to
    a correlation, so that "nothing significant" with few pairs is not read as "no effect"."""
    if n < 4:
        return None
    from scipy.stats import norm
    return float(math.tanh((norm.ppf(1 - alpha / 2) + norm.ppf(power)) / math.sqrt(n - 3)))


def catalog_units() -> dict:
    """The unit of each catalogue column, as the analyses receive it (the catalogue's unit for the analysis)."""
    return {v.column: v.unit_analysis for v in catalog.CATALOG.values()}
