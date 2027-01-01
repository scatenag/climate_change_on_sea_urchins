"""The case's pipeline and the generic engine on the same frozen fixture (M1.9, L1): where the A/B comparison of the pipeline
with the engine of 30/12/2026 measured them equal, the files are equal, through a map of their keys and columns.

Both run in this process, on tests/fixtures/paper_mpb_2026/data: the pipeline through `golden_pipeline_results` (the same
session fixture as the golden master, so the suite runs it once), the engine through `livorno_engine_run` (`ccsu-run-study`
on examples/livorno_paracentrotus/study_engine.yaml, with the inputs made by scripts/prepare_livorno_engine_inputs.py). Each
test compares the engine with two copies of the pipeline's files:
- `pipeline`: the pipeline as it runs now. It shares its functions with the engine, so a change to a shared function (the QLR,
  the Pettitt test, the decomposition) moves both together and this comparison stays equal: it sees one path drift away from
  the other;
- `reference`: the pipeline's files frozen with the golden master (tests/fixtures/results_v1_5_0). It sees a change to a
  shared function too, which moves the engine away from the frozen files.

Asserted equal:
- `changepoint`: the monthly series and the sequence of the trials;
- `negative_control`: trend, contrast at the split date, the QLR at both trims, the replicate outlier check;
- `regime_shift`: the Pettitt break of the response and its p;
- `period_split`: the response's monthly contrast and the per-trial contrast;
- `timeseries`: the trend of the decomposition of the response, O2, pH, salinity and CO2 over the whole period, on the months
  that end seven months before the first month the pipeline's data file lacks an environmental variable (the CO2 gap: its six
  months before are left out); and over the period before the split date, on every month. The trend is the centred moving
  average whatever the model (additive or multiplicative): the model would show only in the seasonal part, which is not
  comparable (below);
- `stationarity` of O2, pH and salinity: the two test different months (the pipeline one month more), so the files are not
  compared value by value. Both are the same function (`stationarity.test_series`) on the same series: the pipeline's file is
  that function on the fixture's series, the engine's on the same series up to its last month.

Tolerance. Against `pipeline`: both call the same functions on the same data on the same machine, and the bootstrap draws come
from the same seed, so nothing depends on the machine between the two; `rtol` 1e-9 only absorbs the order of a floating point
sum (phi differs at 1e-17). Against `reference`, frozen on another machine: the golden master's tolerance of each file (1e-6
for closed-form statistics, 1e-4 for the seeded bootstrap of the change points), its headroom across machines. No ARIMA order,
no optimizer and no R enter these files.

Expected differences, not asserted (EXPECTED_DIFFERENCES below, with their causes): this test pins no number of either side
where the two differ by method or by data.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "fixtures" / "paper_mpb_2026" / "data"
REFERENCE = HERE / "fixtures" / "results_v1_5_0"
pytestmark = pytest.mark.golden      # it reruns the whole pipeline (shared with the golden master in one session)

RTOL, ATOL = 1e-9, 0.0             # no absolute tolerance: the p values of the response are below 1e-20
REFERENCE_RTOL = {"changepoint_response.json": 1e-4, "negative_control.json": 1e-4}    # tests/test_golden_master.py's tiers
REFERENCE_RTOL_DEFAULT = 1e-6
TREND_REACH_MONTHS = 6               # the trend is a centred 12-month moving average: a missing row reaches 6 months back

EXPECTED_DIFFERENCES = {
    "file schemas": "names and keys of the engine's files are not those of the pipeline's: compared through the maps below",
    "changepoint: extra keys": "the engine adds trim, alpha, significant, toward_adverse, last_before_date, the means, the "
                               "series, months_without_measurement, n_tied and temporal_resolution; 'ordering' is worded "
                               "differently (the order is the same: the input script writes the trials by date, then ID)",
    "negative_control: published split": "the pipeline's extra contrast at 2016-01-01 has no field in format 2",
    "negative_control: outlier identity": "the pipeline names the trial by ID, the engine by the line of the file",
    "regime_shift: Pettitt means": "the engine's mean before includes the break, the last value before the change (Pettitt "
                                   "1979, declared in its summary: ADR-0025, N3); the pipeline's leaves it out",
    "regime_shift: other series": "heatwave catalogue (Hobday against the pipeline's detection), complete years only, and the "
                                  "temperature source (ADR-0022)",
    "period_split: environment": "the pipeline tests the rows complete in every variable (joint dropna: the CO2 gap removes "
                                 "that month from all of them) and its dataset runs one month past the SST; the engine tests "
                                 "each series on its own months up to the end of the SST; temperature source (ADR-0022)",
    "timeseries: seasonal and residual": "the pipeline counts the 12-month period in rows after its joint dropna, so past the "
                                         "CO2 gap the months shift, and the seasonal part, averaged over the whole series, "
                                         "differs everywhere",
    "timeseries: trend after the gap": "the same joint dropna; the engine's CO2 run stops at the gap; the pipeline's data run "
                                       "one month past the SST, which moves the trend at the end",
    "timeseries: after the split": "the CO2 gap and the month past the SST fall after the split date",
    "timeseries: temperature, PCA, Sen and Mann-Kendall": "temperature source (ADR-0022); PCA on complete measured months; "
                                                          "the trend tests are the engine's only",
    "stationarity: statistics": "the pipeline's data have one month past the end of the SST, the engine's grid ends with "
                                "the SST: the statistics are on one month more (their conclusions are not compared: with "
                                "different months they could agree by chance)",
    "stationarity: CO2, response, heatwave metrics, temperature": "CO2 on rows put side by side across its gap (pipeline) "
                                                                  "against its longest run (engine); the response is not "
                                                                  "tested in the engine (10 consecutive months); catalogue; "
                                                                  "temperature source",
}


class Sides:
    """The pipeline's files (run now, or frozen with the golden master), the engine's files, and the rtol of a pipeline file."""

    def __init__(self, pipeline: Path, engine: Path, frozen: bool):
        self.pipeline, self.engine, self.frozen = pipeline, engine, frozen

    def rtol(self, name):
        return REFERENCE_RTOL.get(name, REFERENCE_RTOL_DEFAULT) if self.frozen else RTOL

    def json(self, side, name):
        return json.loads((getattr(self, side) / name).read_text())


@pytest.fixture(params=["pipeline", "reference"])
def sides(request, golden_pipeline_results, livorno_engine_run):
    code, _, engine = livorno_engine_run
    assert code == 0
    frozen = request.param == "reference"
    return Sides(REFERENCE if frozen else golden_pipeline_results, engine, frozen)


def _same(a, b, where, rtol):
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        assert np.isclose(a, b, rtol=rtol, atol=ATOL), f"{where}: pipeline {a!r}, engine {b!r}"
    elif isinstance(a, dict):
        assert isinstance(b, dict), where
        for k in a:
            _same(a[k], b[k], f"{where}.{k}", rtol)
    elif isinstance(a, list):
        assert len(a) == len(b), f"{where}: {len(a)} against {len(b)} items"
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]", rtol)
    else:
        assert a == b, f"{where}: pipeline {a!r}, engine {b!r}"


def _pick(d, keys):
    return {k: d[k] for k in keys}


# --- changepoint ----------------------------------------------------------------------------------------------------

CHANGEPOINT_KEYS = ["n", "phi", "F_max", "break_index", "break_date", "p_value", "ci90_lo_date", "ci90_hi_date", "B", "seed"]


@pytest.mark.parametrize("part", ["monthly_series", "ordinal_sequence"])
def test_the_changepoint_of_the_response_is_the_same(sides, part):
    name = "changepoint_response.json"
    a, b = sides.json("pipeline", name)[part], sides.json("engine", name)[part]
    _same(_pick(a, CHANGEPOINT_KEYS), _pick(b, CHANGEPOINT_KEYS), f"changepoint.{part}", sides.rtol(name))


# --- negative control -----------------------------------------------------------------------------------------------

QLR_KEYS = ["n", "phi", "F_max", "break_index", "p_value", "ci90_lo_index", "ci90_hi_index", "B", "seed", "trim", "break_date",
            "n_pre", "n_post", "mean_pre", "mean_post"]
OUTLIER_KEYS = ["threshold_sd", "pooled_replicate_sd", "n_flagged"]
FLAG_KEYS = ["date", "flagged_replicate", "replicate_values", "deviation_from_other_two", "threshold"]


def test_the_negative_control_is_the_same(sides):
    name = "negative_control.json"
    a, b, rtol = sides.json("pipeline", name), sides.json("engine", name), sides.rtol(name)
    _same([a["n_trials_total"], a["n_with_negative_control"]], [b["n_determinations"], b["n_with_control"]], "counts", rtol)
    _same(a["trend"], _pick(b["trend"], list(a["trend"])), "trend", rtol)
    _same(a["pre_post_current_split"], _pick(b["contrast"], list(a["pre_post_current_split"])), "contrast", rtol)
    by_trim = {c["trim"]: c for c in b["changepoints"]}
    for key, trim in [("trim_0.10_primary", 0.10), ("trim_0.15_module_default", 0.15)]:
        _same(_pick(a["changepoint_qlr_ar1"][key], QLR_KEYS), _pick(by_trim[trim], QLR_KEYS), f"QLR {trim}", rtol)
    fa, fb = a["replicate_outlier_flags"], b["replicate_outliers"]
    _same(_pick(fa, OUTLIER_KEYS), _pick(fb, OUTLIER_KEYS), "outliers", rtol)
    _same([_pick(f, FLAG_KEYS) for f in fa["flags"]], [_pick(f, FLAG_KEYS) for f in fb["flags"]], "outlier flags", rtol)


# --- regime shift: the response's Pettitt ---------------------------------------------------------------------------

def test_the_pettitt_break_of_the_response_is_the_same(sides):
    rtol = sides.rtol("regime_shift_summary.json")
    a = sides.json("pipeline", "regime_shift_summary.json")["response_regime_shift"]
    b = sides.json("engine", "regime_shift_summary.json")["response_regime_shift"]
    _same([a["break"], a["p"]], [b["break"], b["p_value"]], "summary", rtol)
    ca = pd.read_csv(sides.pipeline / "regime_shift_changepoints.csv")
    cb = pd.read_csv(sides.engine / "regime_shift_changepoints.csv")
    ra = ca[ca["series"] == "EC50"].iloc[0]          # the pipeline names the row by the response's label
    rb = cb[cb["kind"] == "response"].iloc[0]
    _same([ra["break_date"], float(ra["p_value"])], [rb["break"], float(rb["p_value"])], "changepoints row",
          sides.rtol("regime_shift_changepoints.csv"))


# --- period split ---------------------------------------------------------------------------------------------------

MONTHLY_CONTRAST_KEYS = ["n_pre", "n_post", "mean_pre", "mean_post", "median_pre", "median_post", "mannwhitney_stat", "mannwhitney_p"]
TRIAL_CONTRAST_KEYS = ["n_pre", "n_post", "mean_pre", "mean_post", "median_pre", "median_post", "sd_pre", "sd_post", "mannwhitney_p"]


def test_the_contrast_of_the_response_before_and_after_the_split_is_the_same(sides):
    tests = sides.json("engine", "period_tests.json")
    a, b = sides.json("pipeline", "kruskal_stats.json")["EC50"], tests["series"]["response"]
    _same(_pick(a, MONTHLY_CONTRAST_KEYS), _pick(b, MONTHLY_CONTRAST_KEYS), "monthly", sides.rtol("kruskal_stats.json"))
    a, b, rtol = sides.json("pipeline", "period_contrast_raw.json"), tests["trials"], sides.rtol("period_contrast_raw.json")
    _same(_pick(a, TRIAL_CONTRAST_KEYS), _pick(b, TRIAL_CONTRAST_KEYS), "per trial", rtol)
    _same(a["decline_pct"], b["change_toward_adverse_pct"], "per trial: decline", rtol)


# --- time series: the trend of the decomposition --------------------------------------------------------------------

def _first_incomplete_month(pipeline_data):
    """The first month the pipeline's data file lacks an environmental variable: from there its joint dropna shifts the rows
    (the response is imputed and the temperature filled by `common.load_data`, so neither removes a month on the fixture)."""
    d = pd.read_csv(pipeline_data / "data_extended.csv", parse_dates=["Datetime"])
    env = [c for c in d.columns if c not in ("Datetime", "EC50")]
    return d.loc[d[env].isna().any(axis=1), "Datetime"].min()


@pytest.mark.parametrize("pipeline_name, engine_name", [("EC50", "response"), ("O2", "O2"), ("pH", "pH"),
                                                        ("Salinity", "Salinity"), ("CO2", "CO2")])
def test_the_trend_of_the_decomposition_is_the_same_before_the_co2_gap(sides, pipeline_name, engine_name):
    gap = _first_incomplete_month(FIXTURE)
    assert pd.notna(gap)                                                    # the premise: the fixture has the gap
    last = gap - pd.DateOffset(months=TREND_REACH_MONTHS + 1)
    name = f"trend_{pipeline_name}.csv"
    a = pd.read_csv(sides.pipeline / name, parse_dates=["Datetime"])
    d = pd.read_csv(sides.engine / "decomposition.csv", parse_dates=["Datetime"])
    b = d[(d["period"] == "all") & (d["series"] == engine_name)]
    a, b = a[a["Datetime"] <= last], b[b["Datetime"] <= last]
    m = a.merge(b, on="Datetime", suffixes=("_pipeline", "_engine"), validate="one_to_one")
    assert len(m) == len(a) == len(b) and len(m) >= 200, (len(a), len(b), len(m))
    assert m["trend_pipeline"].notna().all() and m["trend_engine"].notna().all()
    np.testing.assert_allclose(m["trend_engine"], m["trend_pipeline"], rtol=sides.rtol(name), atol=ATOL)


@pytest.mark.parametrize("variable", ["EC50", "O2", "pH", "Salinity", "CO2"])
def test_the_trend_of_the_decomposition_before_the_split_is_the_same(sides, variable):
    name = "trends_pre.csv"
    a = pd.read_csv(sides.pipeline / name, parse_dates=["Datetime"])
    a = a[a["variable"] == variable]
    d = pd.read_csv(sides.engine / "decomposition.csv", parse_dates=["Datetime"])
    b = d[(d["period"] == "before") & (d["series"] == ("response" if variable == "EC50" else variable))]
    m = a.merge(b, on="Datetime", suffixes=("_pipeline", "_engine"), validate="one_to_one")
    assert len(m) == len(a) == len(b) and len(m) >= 100, (len(a), len(b), len(m))
    assert m["trend_pipeline"].notna().all() and m["trend_engine"].notna().all()
    np.testing.assert_allclose(m["trend_engine"], m["trend_pipeline"], rtol=sides.rtol(name), atol=ATOL)


# --- stationarity ---------------------------------------------------------------------------------------------------

STATIONARITY_KEYS = ["n", "adf_stat", "adf_p", "adf_stationary", "kpss_stat", "kpss_p", "kpss_stationary", "conclusion"]


@pytest.mark.parametrize("variable", ["O2", "pH", "Salinity"])
def test_the_stationarity_is_the_same_function_on_the_same_series(sides, variable):
    from climate_change_on_sea_urchins import stationarity
    name = "stationarity_results.json"
    a = next(r for r in sides.json("pipeline", name) if r["variable"] == variable)
    b = next(r for r in sides.json("engine", name) if r["variable"] == variable)
    last = pd.read_csv(sides.engine / "dataset" / "monthly.csv", parse_dates=["Datetime"])["Datetime"].max()
    series = pd.read_csv(FIXTURE / "data_extended.csv", parse_dates=["Datetime"]).set_index("Datetime")[variable]
    past = int(series[series.index > last].notna().sum())
    assert past >= 1 and a["n"] - b["n"] == past, (a["n"], b["n"], past)    # the premise: the pipeline tests more months
    whole = stationarity.test_series(series.reset_index(drop=True), variable)
    upto = stationarity.test_series(series[series.index <= last].reset_index(drop=True), variable)
    _same(_pick(a, STATIONARITY_KEYS), _pick(whole, STATIONARITY_KEYS), f"{variable}: the pipeline's file", sides.rtol(name))
    _same(_pick(upto, STATIONARITY_KEYS), _pick(b, STATIONARITY_KEYS), f"{variable}: the engine's file", RTOL)
