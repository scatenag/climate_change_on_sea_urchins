"""
Declarative study specification (V2.1): describes a case -- site, response-
series source and aggregation, environment, temporal window -- as data, not
as module-level constants in config.py. config.py loads a study.yaml
through this module instead of hardcoding those values (see docs/adr/0000-
decisioni-rimandate.md for what is deliberately NOT moved here yet).

Fields are driven by what the real EC50 source sheet contains, not an
idealized case -- see docs/roadmap/note-dati-sorgente.md, which documents
its actual traps: `pos`/`neg` are NOT controls (they are the confidence
interval's asymmetric half-widths), most dates record only the month, and
the negative-control replicates are fields of the trial, not a separate
series.

Two representations, kept distinct on purpose (a single ResponseSpec that
mixed them would blur what only exists at the per-trial level -- the
control replicates -- with what only exists at the aggregated level -- the
assay count):
  - ResponseSourceSpec: the per-trial (single-bioassay) source, one row per
    determination, not yet aggregated to any period.
  - ResponseAggregationSpec: how that per-trial source rolls up into the
    period-level series most analyses actually run on.

Format versions (M1.1). `format_version: 1` is the Livorno study as it has always been written
(the key may be absent); `format_version: 2` adds what a study of anyone's own data needs: the
environment named by id in the variable catalogue (catalog.py) instead of dataset names, a CSV
response source, `split_date` optional, the response imputation declared (absent unless declared)
and the contaminant of the endpoint declared. A format this version does not know is refused,
naming it. A format-2 study loads and validates here but the pipeline does not run it yet
(ccsu-run-study, M1.5): common.py says so explicitly.

VariableSpec and WindowSpec exist as models (and appear in the example
study.yaml) for completeness but aren't wired to any fetch script or
consumed anywhere yet -- that is v2.1/provider-adapters (see docs/adr/
0000-decisioni-rimandate.md for what else is still deliberately deferred).
data_dir, split_date (on ResponseSpec, ADR-0007) and mhw_climatology are
wired: common.py resolves and validates them at its own load time.
"""
from __future__ import annotations

import datetime as dt
import os
import re
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from . import catalog

SUPPORTED_FORMATS = (1, 2)
BREAKS_BOOTSTRAP_DEFAULT = 999       # draws of the QLR bootstrap in the engine (M1.9, F3): 3000 (Livorno) took ~22 s per series of 240


class SiteSpec(BaseModel):
    """An oceanographic monitoring site -- in practice, a Copernicus Marine
    grid cell (a nearest-cell approximation of the real site; see CLAUDE.md's
    "Contesto scientifico utile" on when that approximation breaks down)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str
    lat: float
    lon: float
    name: str
    bbox_delta: float = Field(..., description="Bounding-box half-width, degrees")


class ResponseColumnMap(BaseModel):
    """Explicit source-column -> canonical-field mapping for the per-trial
    response source. Never deduced from column names: in the current source
    sheet, the columns named `pos`/`neg` are NOT controls -- they are
    `UL-EC50` and `EC50-LL`, the asymmetric confidence-interval half-widths
    (see note-dati-sorgente.md). Declaring the mapping explicitly is what
    keeps that kind of misreading from happening again, to a human or to
    code working from the sheet."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    date: str
    value: str
    ci_low: str
    ci_high: str


class ResponseSourceSpec(BaseModel):
    """The per-trial (single-bioassay) source: one row per determination."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    type: Literal["google_sheet"]
    sheet_id: str
    temporal_resolution: str = Field(
        ..., description="Declared, not implied. In the current source, most "
        "rows record only the month, not a real day -- treating the dates as "
        "day-resolution would be a silent overstatement of precision."
    )
    column_map: ResponseColumnMap
    control_columns: list[str] | None = Field(
        default=None,
        description="Per-trial validity-control replicate columns (e.g. "
        "negative-control malformation-rate replicates), present only on a "
        "subset of trials. These are fields of the observation, not an "
        "independent series -- they share the trial's own date.",
    )


class ResponseCsvColumnMap(BaseModel):
    """Column mapping for a CSV response source: explicit, never deduced from names. The
    confidence interval is optional, but its two ends come together."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    date: str
    value: str
    ci_low: str | None = None
    ci_high: str | None = None

    @model_validator(mode="after")
    def _ci_in_pairs(self):
        if (self.ci_low is None) != (self.ci_high is None):
            raise ValueError("ci_low and ci_high must be given together, or both left out")
        return self


_BARE_CSV_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.csv$")
_DATE_FORMAT = re.compile(r"^(%[YmdHMSbB]|[-/.: T])+$")


class ResponseCsvSourceSpec(BaseModel):
    """A response series in a CSV file the user provides (format 2). The file is named, never
    located: a bare file name, resolved by whoever loads the study (the package, the upload),
    so a study can never point the tool at a path of its own choosing."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    type: Literal["csv"]
    file: str
    temporal_resolution: Literal["day", "month"] = Field(
        ..., description="Declared, not implied, as for the sheet source.")
    granularity: Literal["per_trial", "aggregated"] = Field(
        ..., description="per_trial: one row per determination, rolled up by `aggregation`; "
        "aggregated: one row per period already.")
    column_map: ResponseCsvColumnMap
    control_columns: list[str] | None = None
    control_label: str | None = Field(
        default=None, description="What the control columns measure, in words (e.g. 'malformed larvae'); without it the "
        "results say 'negative control'.")
    control_unit: str | None = Field(default=None, description="The unit of the control columns; without it none is shown.")
    tie_order: Literal["file_order", "none"] = Field(
        default="file_order", description="How rows with the same date are ordered when the individual determinations are "
        "read as a sequence (change points, negative controls): file_order, the order of the lines of the file; none, no order "
        "is implied, so a sequence with repeated dates is not analysed.")
    delimiter: Literal[",", ";", "\t", "|"] = Field(
        default=",", description="Field separator. Declared, never guessed: a file that does not match is "
        "refused with what it looks like.")
    decimal: Literal[".", ","] = Field(default=".", description="Decimal separator of the numbers.")
    date_format: str = Field(
        default="%Y-%m-%d", description="strptime format of the date column (ISO by default). A file "
        "whose dates do not match is refused; dd/mm and mm/dd are never told apart by guessing. "
        "%b and %B read month names in English (Jan, January), whatever the language of the system. "
        "Two-digit years (%y) are not accepted: export with four digits.")

    @field_validator("date_format")
    @classmethod
    def _date_format_is_plain(cls, v: str) -> str:
        if "%y" in v:
            raise ValueError(
                f"date_format {v!r}: %y (two-digit year) is not accepted, because the century would be decided "
                "by the parser; export the dates with a four-digit year (%Y)")
        has_month = any(d in v for d in ("%m", "%b", "%B"))
        if not _DATE_FORMAT.match(v) or "%Y" not in v or not has_month:
            raise ValueError(
                f"date_format {v!r} must use only %Y %m %d %H %M %S %b %B and the separators - / . : T and space, "
                "and contain a four-digit year (%Y) and a month (%m, or %b / %B for month names)")
        return v

    @model_validator(mode="after")
    def _format_is_coherent(self):
        if self.delimiter == self.decimal:
            raise ValueError("delimiter and decimal separator cannot be the same character")
        if self.temporal_resolution == "day" and "%d" not in self.date_format:
            raise ValueError("temporal_resolution day needs a date_format with %d")
        return self

    @field_validator("file")
    @classmethod
    def _file_is_a_bare_csv_name(cls, v: str) -> str:
        if not _BARE_CSV_NAME.match(v):
            raise ValueError(
                f"file {v!r} must be a bare file name ending in .csv (letters, digits, '.', '_', '-'; "
                "no directories, not starting with a dot)")
        return v


class ResponseAggregationSpec(BaseModel):
    """How the per-trial source above rolls up into a period-level series.
    A distinct representation from the source itself: the count this
    produces exists only here, never per trial -- it counts trials
    aggregated into a period, not a biological sample size."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    period: str = Field(..., description="e.g. 'month'")
    method: Literal["mean"]
    count_field: str = Field(
        ..., description="Canonical name for the resulting per-period trial "
        "count (e.g. 'n_assays'). Deliberately not 'n': that reads as "
        "biological sample size, which this is not."
    )


class ImputationSpec(BaseModel):
    """How months without a real measurement are filled. A scientific choice, written in the
    study (CLAUDE.md invariant 6); a response that declares none is never imputed."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    method: Literal["centered_rolling_mean"]
    window_months: int = Field(..., ge=2)
    min_periods: int = Field(..., ge=1)
    passes: int = Field(..., ge=1, le=3, description="How many times the fill is applied, each "
                        "pass on the series the previous one produced.")

    @model_validator(mode="after")
    def _min_periods_fit_the_window(self):
        if self.min_periods > self.window_months:
            raise ValueError("min_periods cannot exceed window_months")
        return self


class ContaminantSpec(BaseModel):
    """The substance an ecotoxicological endpoint is about; analyses specific to a substance
    (copper speciation) declare they need it."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    name: str
    cas: str | None = None


class ResponseSpec(BaseModel):
    """A response series: what is measured, on what population/individual,
    and how the raw per-trial source becomes the aggregated series most
    analyses run on. See docs/roadmap/note-dati-sorgente.md for why each
    field here is shaped the way it is."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str
    label: str = Field(
        ..., description="Human-readable name for output artifacts (results/ "
        "CSV/JSON headers, dashboard labels) -- distinct from `id`, which is "
        "a slug. Writing a literal like 'EC50' at an output boundary instead "
        "of reading it from here is the artifact-identity invariant "
        "(CLAUDE.md #4) being violated, not honored."
    )
    nature: Literal["population_proxy", "index", "toxicological_endpoint", "biomarker"] = Field(
        ..., description="What kind of quantity this is. Never default to "
        "'biomarker' as a generic label for 'response series' -- most "
        "response series, including the current EC50 case, are not "
        "biomarkers, and calling one that is scientifically wrong."
    )
    adverse_direction: Literal["decrease", "increase"] = Field(
        ..., description="Which way the value moves when the organism's "
        "condition gets WORSE -- not 'higher/lower is better', since "
        "'better' flips meaning depending on who's asking and this field "
        "must not."
    )
    unit: str = Field(..., description="UCUM unit string, e.g. 'ug/L'")
    split_date: str | None = Field(
        default=None, description="ISO date (YYYY-MM-DD): the pre/post regime-shift "
        "boundary estimated for THIS response series (docs/adr/0001 -- a "
        "rank-based estimate, deliberately not reconciled with "
        "changepoint.py's own QLR/AR(1) estimate on the same series). Per-"
        "response, not a shared constant: a second response series has its "
        "own regime shift, possibly at a different date. Required in format 1; "
        "optional in format 2, where without it the pre/post analyses are switched "
        "off with the reason. Validated at common.py's load time against the actual "
        "response series' date range, not here (this module never reads data/)."
    )
    source: Annotated[ResponseSourceSpec | ResponseCsvSourceSpec, Field(discriminator="type")]
    aggregation: ResponseAggregationSpec | None = None
    imputation: ImputationSpec | None = None
    contaminant: ContaminantSpec | None = None
    assay_water: Literal["site_natural_seawater", "other_natural_seawater", "artificial_seawater"] | None = Field(
        default=None, description="The water the assays were run in. The copper speciation of the generic engine runs only "
        "with natural seawater of the site (the pH of the site is then the pH of the assays); absent: not declared.")
    split_date_basis: Literal["estimated_from_this_series", "external"] | None = Field(
        default=None, description="How the split date was chosen: estimated from this same series (the before/after p values "
        "are then optimistic, because the date was chosen where the two sides differ most) or external to these data (fixed "
        "without looking at them, such as an event known beforehand). Absent: the outputs say it is not declared.")

    @field_validator("split_date")
    @classmethod
    def _split_date_is_iso(cls, v: str | None) -> str | None:
        if v is not None:
            try:
                dt.date.fromisoformat(v)
            except ValueError:
                raise ValueError(f"split_date {v!r} is not an ISO date (YYYY-MM-DD)") from None
        return v

    @model_validator(mode="after")
    def _aggregation_when_rows_are_trials(self):
        needs = isinstance(self.source, ResponseSourceSpec) or self.source.granularity == "per_trial"
        if needs and self.aggregation is None:
            raise ValueError(f"response {self.id!r}: per-trial rows need an `aggregation` rule")
        return self


class VariableSpec(BaseModel):
    """An environmental variable fetched from a provider. Declared for this
    step's completeness; not yet consumed by any fetch script -- see module
    docstring."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str
    provider: str
    dataset: str
    variable: str
    unit: str


class EnvironmentRef(BaseModel):
    """An environmental variable named by its id in the catalogue (format 2)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    catalog_id: str
    dataset: str | None = Field(
        default=None, description="The Copernicus dataset the series was downloaded from, as the app records it (ADR-0026): "
                                  "when given it must be the one the catalogue chooses for every site of the study.")


class TemperatureCovariateSpec(BaseModel):
    """Which temperature the analyses of a format 1 study read (ADR-0022): the monthly series of one `environment` entry,
    and what a month that series lacks takes. It declares what common.load_data does; nothing else is implemented, so no
    other choice is accepted."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    environment_id: str = Field(..., description="The id of the monthly sea-water temperature among `environment`.")
    missing_months: Literal["daily_sst_monthly_mean"] = Field(
        ..., description="What a month without a value in that series takes: the monthly mean of the daily SST.")


class WindowSpec(BaseModel):
    """A named temporal window of the study: one pipeline run computes each
    declared window's statistics into results/<study_id>/<window_id>/.
    Checked here against itself only; overlap with the actual data is
    checked in common.py (this module never reads data/)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(
        ..., pattern=r"^[a-z0-9][a-z0-9_-]*$",
        description="Becomes a directory name under results/<study_id>/, "
        "hence a lowercase slug."
    )
    start: dt.date
    end: dt.date

    @model_validator(mode="after")
    def _start_before_end(self):
        if not self.start < self.end:
            raise ValueError(f"window {self.id!r}: start {self.start} must precede end {self.end}")
        return self


class MhwClimatologySpec(BaseModel):
    """The daily-SST baseline period Marine Heatwave detection (Hobday et
    al. 2016) computes its per-day-of-year threshold from. A scientific
    choice, not a code default (CLAUDE.md invariant #6) -- previously
    mhw_detection.py's own CLIM_START/CLIM_END module constants."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    baseline_start_year: int
    baseline_end_year: int


class CcmEmbeddingSpec(BaseModel):
    """The delay embedding of convergent cross mapping (Sugihara et al. 2012): E dimensions, tau months apart."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    E: int = Field(default=3, ge=2, le=10, description="Embedding dimension.")
    tau: int = Field(default=1, ge=1, le=12, description="Delay between the coordinates, in months.")


class MhwLagsSpec(BaseModel):
    """Choices of the monthly heatwave -> response analyses of the generic engine (mhw_analysis, mhw_robustness; M1.9,
    ADR-0025 family F1, PROVISIONAL). Every field has a documented default, written into the outputs that use it."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    ardl_response_lags: int = Field(default=3, ge=1, le=12, description="Lags of the response itself in the ARDL model.")
    warm_season_months: list[int] | None = Field(
        default=None, description="Three consecutive calendar months (1-12; December to February is consecutive) of the warm "
        "season of the robustness battery. Absent: the three consecutive months with the highest mean temperature over the "
        "climatology baseline years.")
    ccm_embedding: CcmEmbeddingSpec = Field(default_factory=CcmEmbeddingSpec)
    wavelet_band_months: list[int] = Field(
        default=[2, 8], description="[shortest, longest] period, in months, of the wavelet coherence band; the shortest is "
        "at least 2 (a monthly series cannot show a shorter period).")
    ml_permutation_repeats: int = Field(default=20, ge=5, le=200, description="Shuffles per feature of the permutation "
                                        "importance of the random forest (the slowest step of the battery: about 1 s each on "
                                        "20 years).")
    wavelet_surrogates: int = Field(default=999, ge=99, le=9999, description="Circular-shift surrogates of the wavelet "
                                    "significance; the smallest p it can give is 1/(surrogates+1).")

    @field_validator("warm_season_months")
    @classmethod
    def _three_consecutive_months(cls, v):
        if v is None:
            return v
        if len(v) != 3 or any(not 1 <= m <= 12 for m in v):
            raise ValueError("warm_season_months must be three calendar months, 1 to 12")
        if [(v[0] - 1 + k) % 12 + 1 for k in range(3)] != list(v):
            raise ValueError(f"warm_season_months must be three consecutive months in order, e.g. [7, 8, 9] or [12, 1, 2]; got {v}")
        return v

    @field_validator("wavelet_band_months")
    @classmethod
    def _band(cls, v):
        if len(v) != 2 or v[0] < 2 or v[1] <= v[0]:
            raise ValueError(f"wavelet_band_months must be [shortest, longest] with 2 <= shortest < longest; got {v}")
        return v


class DlnmSpec(BaseModel):
    """The distributed-lag non-linear model of the generic engine (M1.9, ADR-0025 family F6, PROVISIONAL). Its lags are
    0..`max_lag_months`."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    exposure: Literal["mhw_peak_intensity", "mhw_days", "mhw_cum_intensity"] = Field(
        default="mhw_peak_intensity", description="The monthly heatwave metric the model reads as the exposure; 0 is a month "
        "without any heatwave, and the effects are centred there.")
    var_df: int = Field(default=3, ge=2, le=6, description="Degrees of freedom of the natural spline on the exposure.")
    lag_df: int = Field(default=3, ge=3, le=6, description="Degrees of freedom of the B-spline over the lags, with an "
                        "intercept: degree 3, or 2 when 3 (a cubic one needs 4).")
    surrogates: int = Field(default=199, ge=19, le=999, description="Circular time shifts of the exposure that give the p of "
                            "the likelihood-ratio test (seed: analysis.seed); the smallest p is 1 / (surrogates + 1).")


class ForecastScenarioSpec(BaseModel):
    """One scenario of the forecast: how each exogenous variable changes per decade from the recent monthly climatology, and
    where those rates come from (for example a regional climate projection)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    name: str = Field(..., min_length=1, max_length=60)
    source: str = Field(..., min_length=1, description="Where the rates come from (a publication, a projection, a choice).")
    deltas_per_decade: dict[str, float] = Field(..., description="Change per decade of each exogenous variable, by catalogue "
                                                "id, in the unit of the analysis of that variable.")


FORECAST_REFERENCE_SCENARIOS = ("persistence", "trend continuation")


class ForecastSpec(BaseModel):
    """The projection of the response under declared scenarios (generic engine, M1.9, ADR-0025 family F6, PROVISIONAL). Absent:
    no forecast. A projection conditional on the scenarios, not a prediction."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    exogenous: list[str] = Field(..., min_length=1, description="Catalogue ids of the variables the response is regressed on "
                                 "(at lag 0); each must be listed in `environment`.")
    training_start: dt.date | None = Field(default=None, description="First month of the training period; absent: the split "
                                           "date of the response when declared, otherwise the first month of the data.")
    horizon_years: int = Field(default=10, ge=1, le=20, description="Years projected; at most half of the training period.")
    scenarios: list[ForecastScenarioSpec] = Field(..., min_length=1, description="At least one; persistence and trend "
                                                  "continuation are always added as references.")

    @model_validator(mode="after")
    def _scenarios_cover_the_variables(self):
        if len(set(self.exogenous)) != len(self.exogenous):
            raise ValueError("forecast.exogenous lists a variable more than once")
        names = [s.name for s in self.scenarios]
        if len(set(names)) != len(names):
            raise ValueError("forecast.scenarios: two scenarios have the same name")
        for s in self.scenarios:
            if s.name.strip().lower() in FORECAST_REFERENCE_SCENARIOS:
                raise ValueError(f"forecast scenario {s.name!r}: the name of a reference scenario the engine always adds")
            if set(s.deltas_per_decade) != set(self.exogenous):
                raise ValueError(f"forecast scenario {s.name!r} must give a change per decade for each exogenous variable "
                                 f"({', '.join(self.exogenous)}), no more and no fewer; it gives "
                                 f"{', '.join(sorted(s.deltas_per_decade)) or 'none'}")
        return self


class BreaksSpec(BaseModel):
    """Choices of the change-point analyses of the engine (changepoint, mhw_annual_changepoint, negative_control; M1.9, family
    F3, PROVISIONAL in ADR-0025)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    bootstrap: int = Field(default=BREAKS_BOOTSTRAP_DEFAULT, ge=499, le=10000, description="Bootstrap draws of the QLR change-point "
                           "test, for its p value and for the interval of the break's position.")
    negative_control_qlr_trims: list[float] = Field(
        default_factory=lambda: [0.15], min_length=1, description="The share of the control series left out at each end "
        "when the QLR test looks for a break; one test per value.")

    @field_validator("negative_control_qlr_trims")
    @classmethod
    def _trims_in_range(cls, v: list[float]) -> list[float]:
        bad = [t for t in v if not 0.05 <= t <= 0.25]
        if bad:
            raise ValueError(f"negative_control_qlr_trims {bad}: each trim must be between 0.05 and 0.25")
        if len(set(v)) != len(v):
            raise ValueError("negative_control_qlr_trims lists a trim more than once")
        return v


class ThermalThresholdMMM(BaseModel):
    """The threshold of the thermal dose from the site's own SST: the maximum of the monthly-mean climatology of the
    baseline years (MMM, the reference value of NOAA Coral Reef Watch) plus an offset. A threshold of the site, not of
    the species."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    method: Literal["climatology_mmm"]
    offset_degC: float = Field(default=0.0, ge=-5, le=5, description="Added to the MMM.")


class ThermalThresholdDeclared(BaseModel):
    """A threshold the study declares (for example a physiological threshold of the species), with its source."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    method: Literal["declared"]
    value_degC: float = Field(..., ge=-2, le=40)
    source: str = Field(..., min_length=1, max_length=300,
                        description="Where the value comes from (a reference): text shown with the results, never interpreted.")


class ThermalDoseSpec(BaseModel):
    """Choices of the cumulative thermal dose (thermal_legacy in the generic engine, M1-9-METODO §13, PROVISIONAL)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    threshold: Annotated[ThermalThresholdMMM | ThermalThresholdDeclared, Field(discriminator="method")] = Field(
        default_factory=lambda: ThermalThresholdMMM(method="climatology_mmm"),
        description="Default: the MMM of the baseline (climatology_mmm, offset 0).")
    windows_months: list[int] = Field(default=[12, 24, 36], min_length=1, max_length=10,
                                      description="Trailing windows (months, whole years) the dose is summed over; two "
                                                  "tests each.")
    min_window_coverage: float = Field(default=1.0, ge=0.5, le=1.0, description="Share of a window's days the daily SST "
                                       "must cover; below it the dose of that month is missing.")
    sensitivity_offsets_degC: list[float] = Field(default=[-2.0, -1.0, 0.0, 1.0, 2.0], min_length=1, max_length=11,
                                                  description="Thresholds around the chosen one (0 included), at every "
                                                              "window (descriptive).")

    @field_validator("windows_months")
    @classmethod
    def _windows(cls, v: list[int]) -> list[int]:
        if any(w < 12 or w > 120 for w in v):
            raise ValueError("windows_months must be between 12 and 120 months")
        if any(w % 12 for w in v):
            raise ValueError("windows_months must be whole years (multiples of 12): a window with part of a year brings "
                             "the season of the measurement into the dose")
        if len(set(v)) != len(v):
            raise ValueError("windows_months lists a window more than once")
        return sorted(v)

    @field_validator("sensitivity_offsets_degC")
    @classmethod
    def _offsets(cls, v: list[float]) -> list[float]:
        if any(abs(o) > 5 for o in v):
            raise ValueError("sensitivity_offsets_degC must be between -5 and 5")
        if len(set(v)) != len(v):
            raise ValueError("sensitivity_offsets_degC lists an offset more than once")
        if 0 not in v:
            raise ValueError("sensitivity_offsets_degC must include 0, the chosen threshold")
        return sorted(v)


class SeaSpec(BaseModel):
    """The superposed epoch analysis around the heatwave peaks (`mhw_lag_extra` in the generic engine, M1.9, PROVISIONAL)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    lags_before_months: int = Field(default=6, ge=0, le=12, description="Months before the peak in the composite; the "
                                    "months after it are `max_lag_months`.")
    bootstrap: int = Field(default=999, ge=199, le=9999, description="Random draws of the seasonal null (the same "
                           "calendar month of another year, one per event).")


class AnnualSpec(BaseModel):
    """The annual analyses of the generic engine (`mhw_lag_annual`, `mhw_annual_changepoint`, the annual series of
    `regime_shift`; M1.9, PROVISIONAL): which years, when a year starts, how many measured months make a year of the response,
    and the lags in years."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    years: tuple[int, int] | None = Field(default=None, description="[first, last] heatwave year, each named by the year it "
                                          "starts in (2004 is July 2004 to June 2005 when the year starts in July); absent: "
                                          "every complete year (the daily SST covers it in full) with enough measured months.")
    year_start_month: int | None = Field(
        default=None, ge=1, le=12, description="First calendar month (1-12) of the heatwave year of the annual analyses. "
        "Absent: January, or July when the warmest month of the climatology baseline (monthly means) falls in November to "
        "April; warm_season_months does not change it.")
    min_response_months: int = Field(default=6, ge=1, le=12, description="Measured months a year of the response needs.")
    max_lag_years: int = Field(default=3, ge=0, le=5, description="Lags 0..max_lag_years are tested.")

    @model_validator(mode="after")
    def _ordered(self):
        if self.years is not None and self.years[0] > self.years[1]:
            raise ValueError(f"analysis.annual.years: the first year {self.years[0]} is after the last {self.years[1]}")
        return self


class CorrelationsSpec(BaseModel):
    """Choices of the correlations between trend components (generic engine, M1.9; PROVISIONAL, ADR-0025)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    response_presmoothing_months: int | None = Field(
        default=None, ge=2, le=36, description="A centred moving average of this many months applied to the response before its "
        "decomposition; absent: none (the trend of the decomposition is already a 2x12 moving average).")


class AnalysisSpec(BaseModel):
    """Choices of the analyses that were constants in the code (invariant 6)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    max_lag_months: int = Field(default=12, ge=1, le=60, description="Lags 0..max_lag_months are tested; the "
                                "number of tests declared in the results comes from it.")
    seed: int = Field(default=0, ge=0, description="The one seed of every random step of the analyses (bootstrap, "
                      "surrogates, machine learning) of the generic engine.")
    thermal_dose: ThermalDoseSpec = Field(default_factory=ThermalDoseSpec, description="The cumulative thermal dose "
                                          "(generic engine).")
    alpha: float = Field(default=0.05, ge=0.001, le=0.1, description="The significance level the texts and verdicts of the "
                         "generic engine use.")
    decomposition: Literal["additive", "multiplicative"] = Field(
        default="additive", description="The model of the seasonal decomposition (period 12 months) of the generic engine. "
        "Multiplicative only for series whose values are all above 0.")
    correlations: CorrelationsSpec = Field(default_factory=CorrelationsSpec)
    mhw_lags: MhwLagsSpec = Field(default_factory=MhwLagsSpec, description="Monthly heatwave -> response analyses (F1).")
    breaks: BreaksSpec = Field(default_factory=BreaksSpec, description="The change-point analyses (M1.9).")
    sea: SeaSpec = Field(default_factory=SeaSpec)
    annual: AnnualSpec = Field(default_factory=AnnualSpec)
    dlnm: DlnmSpec = Field(default_factory=DlnmSpec)
    forecast: ForecastSpec | None = Field(default=None, description="Absent: the forecast is off.")


class StudySpec(BaseModel):
    """Top-level study specification: everything a case declares about
    itself. See examples/livorno_paracentrotus/study.yaml for the current
    case, described with exactly today's config.py values."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    format_version: int = Field(default=1, description="Format of this file; absent means 1.")
    id: str
    description: str
    data_dir: str | None = Field(
        default=None, description="Where this study's data/ lives, relative to this "
        "study.yaml's own location. Required in format 1. Resolved to an absolute path by "
        "load_study(), which also checks it exists -- callers (common.py) "
        "always see an absolute, existing directory."
    )
    mhw_climatology: MhwClimatologySpec
    sites: list[SiteSpec]
    responses: list[ResponseSpec]
    environment: list[VariableSpec | EnvironmentRef] = Field(default_factory=list)
    temperature_covariate: TemperatureCovariateSpec | None = Field(
        default=None, description="Format 1 only: which temperature the analyses read.")
    windows: list[WindowSpec] = Field(default_factory=list)
    analysis: AnalysisSpec = Field(default_factory=AnalysisSpec)

    @field_validator("format_version")
    @classmethod
    def _format_is_known(cls, v: int) -> int:
        if v not in SUPPORTED_FORMATS:
            raise ValueError(
                f"format_version {v} is not supported (this version reads formats "
                f"{' and '.join(map(str, SUPPORTED_FORMATS))})")
        return v

    @model_validator(mode="after")
    def _rules_of_the_declared_format(self):
        if self.format_version == 1:
            if self.data_dir is None:
                raise ValueError("data_dir is required in format 1")
            for ref in self.environment:
                if isinstance(ref, EnvironmentRef):
                    raise ValueError(
                        f"environment entry {{catalog_id: {ref.catalog_id}}} needs format_version 2")
            for r in self.responses:
                if r.split_date is None:
                    raise ValueError(f"response {r.id!r}: split_date is required in format 1")
                if isinstance(r.source, ResponseCsvSourceSpec):
                    raise ValueError(f"response {r.id!r}: a csv source needs format_version 2")
            if (chosen := self.temperature_covariate) is not None:
                entries = [e for e in self.environment if e.id == chosen.environment_id]
                if not entries:
                    raise ValueError(f"temperature_covariate names {chosen.environment_id!r}, which environment does not list")
                if len(entries) > 1:
                    raise ValueError(f"temperature_covariate names {chosen.environment_id!r}, which environment lists more than once")
                monthly = catalog.get("temperature_monthly")        # what the code reads: the product the catalogue entry names
                implemented = (monthly.provider, monthly.dataset_multiyear, monthly.variable, monthly.unit_analysis)
                declared = (entries[0].provider, entries[0].dataset, entries[0].variable, entries[0].unit)
                if declared != implemented:
                    raise ValueError(f"temperature_covariate: only the monthly sea-water temperature of the catalogue entry "
                                     f"{monthly.id!r} is implemented (provider, dataset, variable, unit {implemented}); "
                                     f"{chosen.environment_id!r} declares {declared}")
            return self
        # format 2
        if self.temperature_covariate is not None:
            raise ValueError("temperature_covariate is not read in format 2: the temperature of the dataset is the "
                             "monthly mean of the daily SST")
        for ref in self.environment:
            if not isinstance(ref, EnvironmentRef):
                raise ValueError(
                    "format_version 2 environment entries refer to the variable catalogue "
                    "({catalog_id: ...}), not to datasets")
        ids = [ref.catalog_id for ref in self.environment]
        for dup in sorted({i for i in ids if ids.count(i) > 1}):
            raise ValueError(f"environment lists {dup!r} more than once")
        for catalog_id in ids:
            try:
                variable = catalog.get(catalog_id)
            except catalog.CatalogError as e:
                raise ValueError(str(e)) from None
            declared = next(ref.dataset for ref in self.environment if ref.catalog_id == catalog_id)
            for site in self.sites:
                chosen = catalog.source_for(variable, site.lat, site.lon)
                if chosen is None:
                    domains = "; ".join(f"lat {s.domain.lat_min:.2f} to {s.domain.lat_max:.2f}, lon {s.domain.lon_min:.2f} to "
                                        f"{s.domain.lon_max:.2f}" for s in catalog.sources(variable))
                    raise ValueError(
                        f"site {site.name!r} (lat {site.lat}, lon {site.lon}): catalogue variable "
                        f"{catalog_id!r} has no data there, outside the domain of each of its products ({domains})")
                if declared is not None and declared != chosen.dataset_multiyear:
                    raise ValueError(
                        f"site {site.name!r}: environment entry {catalog_id!r} declares the dataset {declared!r}, but the "
                        f"catalogue takes {chosen.dataset_multiyear!r} there")
        if (forecast := self.analysis.forecast) is not None:
            from .analyses import IN_DATASET_ONLY
            for catalog_id in forecast.exogenous:
                if catalog_id not in ids:
                    raise ValueError(f"forecast.exogenous names {catalog_id!r}, which environment does not list")
                if catalog_id in IN_DATASET_ONLY:
                    raise ValueError(f"forecast.exogenous names {catalog_id!r}, which stays in the dataset and no analysis "
                                     "reads (ADR-0022)")
        return self

    @model_validator(mode="after")
    def _window_ids_unique(self):
        ids = [w.id for w in self.windows]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"window ids must be unique, repeated: {dup}")
        return self


class StudySpecError(Exception):
    """Raised for both YAML syntax errors and schema validation errors.

    YAML syntax errors carry a line/column (from PyYAML's own parser).
    Validation errors carry a field path (from pydantic) instead of a line
    number: pydantic validates the already-parsed structure, which has no
    memory of where in the file each value came from. Getting real line
    numbers there too would need a line-preserving YAML loader (e.g.
    ruamel.yaml) -- not added for this step; field paths already say
    which value is wrong precisely enough for the cases this exists to
    catch."""


def load_study(path: str | Path) -> StudySpec:
    """Load and validate a study.yaml. Raises StudySpecError (never a bare
    OSError, yaml.YAMLError or pydantic.ValidationError) on any problem."""
    path = Path(path)
    if not path.is_file():
        raise StudySpecError(f"{path}: no such file")

    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
        raise StudySpecError(f"{path}: invalid YAML{where}: {e}") from e

    try:
        spec = StudySpec.model_validate(raw)
    except ValidationError as e:
        raise StudySpecError(f"{path}: invalid study spec:\n{e}") from e

    if spec.data_dir is not None:
        resolved_data_dir = (path.parent / spec.data_dir).resolve()
        if not resolved_data_dir.is_dir():
            raise StudySpecError(
                f"{path}: data_dir {spec.data_dir!r} does not exist ({resolved_data_dir})"
            )
        spec.data_dir = str(resolved_data_dir)
    return spec


DEFAULT_STUDY_PATH = (Path(__file__).resolve().parent.parent.parent
                      / "examples" / "livorno_paracentrotus" / "study.yaml")


def selected_study_path() -> Path:
    """The study.yaml this process runs: named by the CCSU_STUDY environment
    variable, or DEFAULT_STUDY_PATH (Livorno) if unset."""
    return Path(os.environ.get("CCSU_STUDY") or DEFAULT_STUDY_PATH)


def load_selected_study() -> StudySpec:
    """Loads selected_study_path() -- the one place the selection happens;
    config.py and common.py both call this (common.py can't import
    config.py: config imports this package, whose __init__ imports
    common)."""
    env = os.environ.get("CCSU_STUDY")
    try:
        return load_study(selected_study_path())
    except StudySpecError as e:
        if env:
            raise StudySpecError(f"CCSU_STUDY={env!r}: {e}") from e
        raise


def export_schema(out_path: str | Path) -> None:
    """Write StudySpec's JSON Schema to out_path (editor autocompletion,
    third-party validation)."""
    import json
    Path(out_path).write_text(json.dumps(StudySpec.model_json_schema(), indent=2) + "\n")


def validate_study_cli(argv: list[str] | None = None) -> None:
    """Console entry point: `ccsu-validate-study path/to/study.yaml`."""
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: ccsu-validate-study <path/to/study.yaml>", file=sys.stderr)
        raise SystemExit(2)
    try:
        spec = load_study(argv[0])
    except StudySpecError as e:
        print(f"✗ {e}", file=sys.stderr)
        raise SystemExit(1)
    print(
        f"✓ {argv[0]}: valid study spec "
        f"(id={spec.id!r}, {len(spec.sites)} site(s), {len(spec.responses)} response(s))"
    )
