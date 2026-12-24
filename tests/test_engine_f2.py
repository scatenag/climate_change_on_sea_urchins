"""M1.9, family F2 (the descriptive monthly series): `timeseries`, `correlations` and `period_split` run by `ccsu-run-study` on a
study's own dataset, each value checked against an independent computation on the files the command writes, the parts that the
data cannot carry off with their reasons, and the panels' sentences from the values (ADR-0025, choices PROVISIONAL)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose

from climate_change_on_sea_urchins import correlations, period_split, run_study, study_frames, timeseries
from climate_change_on_sea_urchins.panels import correlations as corr_panel, period_split as split_panel, timeseries as ts_panel
from climate_change_on_sea_urchins.study_spec import StudySpecError, load_study
from test_run_study import CLOCK, _sst, _write_study

VARIABLES = {"ph_monthly": ("pH", 8.1), "salinity_monthly": ("Salinity", 38.0)}


def _make(tmp_path: Path, *, years=12, missing=0.0, imputation=False, split="2009-01-01", basis=None, adverse="decrease",
          environment=("sst_daily", "ph_monthly", "salinity_monthly"), analysis=None, granularity="per_trial", seed=0) -> tuple:
    """A synthetic study of `years` years (from 2003) with a declining response and the monthly variables listed."""
    spec = _write_study(tmp_path / "study", environment=environment, baseline=(2003, 2006), imputation=imputation)
    d = yaml.safe_load(spec.read_text())
    r = d["responses"][0]
    r["adverse_direction"] = adverse
    if split:
        r["split_date"] = split
    if basis:
        r["split_date_basis"] = basis
    if granularity == "aggregated":
        r["source"]["granularity"] = "aggregated"
        r.pop("aggregation")
    if analysis:
        d["analysis"] = analysis
    spec.write_text(yaml.safe_dump(d, sort_keys=False))
    inp = tmp_path / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    end = f"{2003 + years - 1}-12-31"
    _sst(end=end).to_csv(inp / "sst_daily.csv", index=False)
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2003-01-01", f"{2003 + years - 1}-12-01", freq="MS")
    season = np.sin(2 * np.pi * (idx.month - 4) / 12)
    for cid in environment:
        if cid in VARIABLES:
            col, base = VARIABLES[cid]
            values = base * (1 + 0.01 * season) + 0.0004 * base * np.arange(len(idx)) / 12 + rng.normal(0, 0.002 * base, len(idx))
            pd.DataFrame({"Datetime": idx, col: values}).to_csv(inp / f"{cid}.csv", index=False)
    rows = []
    for m in idx:
        if rng.random() < missing:
            continue
        for _ in range(int(rng.integers(1, 4)) if granularity == "per_trial" else 1):
            rows.append((m + pd.Timedelta(days=int(rng.integers(0, 25))),
                         float(30 - 0.4 * (m.year - 2003) + 3 * np.sin(2 * np.pi * m.month / 12) + rng.normal(0, 1.5))))
    resp = pd.DataFrame(rows, columns=["date", "value"])
    if granularity == "aggregated":
        resp = resp.assign(date=resp["date"].dt.to_period("M").dt.to_timestamp())
    resp.assign(date=resp["date"].dt.strftime("%Y-%m-%d")).to_csv(inp / "response.csv", index=False)
    return spec, inp, tmp_path / "out"


def _run(case):
    spec, inp, out = case
    assert run_study.run_study(spec, inp, out, now=CLOCK) == 0, json.loads((out / "progress.json").read_text())["error"]
    return out


def _states(out):
    return {s["id"]: s for s in json.loads((out / "analyses.json").read_text())["analyses"]}


def _monthly(out):
    m = pd.read_csv(out / "dataset" / "monthly.csv", parse_dates=["Datetime"])
    return m.set_index("Datetime")


# --- independent implementations ---------------------------------------------------------------------------------------

def _mk_by_loops(x, t):
    """Hamed & Rao (1998) written out with loops, as the paper states it."""
    n = len(x)
    s = sum(np.sign(x[j] - x[i]) for i in range(n) for j in range(i + 1, n))
    slope = np.median([(x[j] - x[i]) / (t[j] - t[i]) for i in range(n) for j in range(i + 1, n)])
    var = n * (n - 1) * (2 * n + 5) / 18 - sum(c * (c - 1) * (2 * c + 5) for c in np.unique(x, return_counts=True)[1]) / 18
    r = stats.rankdata([x[i] - slope * t[i] for i in range(n)])
    r = r - r.mean()
    denom = sum(v * v for v in r)
    total = 0.0
    for k in range(1, n):
        rho = sum(r[i] * r[i + k] for i in range(n - k)) / denom
        if abs(rho) > 1.959963984540054 / np.sqrt(n):
            total += (n - k) * (n - k - 1) * (n - k - 2) * rho
    var *= 1 + 2 / (n * (n - 1) * (n - 2)) * total
    z = (s - np.sign(s)) / np.sqrt(var)
    return slope, 2 * stats.norm.sf(abs(z))


def _neff_by_loops(a, b):
    """Pyper & Peterman (1998) with Chelton's estimator on the ranks, written out."""
    ra, rb = stats.rankdata(a), stats.rankdata(b)
    n = len(ra)

    def rho(x, j):
        m = x.mean()
        return (n / (n - j)) * sum((x[t] - m) * (x[t + j] - m) for t in range(n - j)) / sum((v - m) ** 2 for v in x)
    inv = 1 / n + 2 / n * sum(rho(ra, j) * rho(rb, j) for j in range(1, n // 5 + 1))
    return min(n, 1 / inv) if inv > 1 / n else n


# --- the shared statistics ----------------------------------------------------------------------------------------------

def test_sens_slope_and_the_modified_mann_kendall_are_those_of_the_paper():
    rng = np.random.default_rng(4)
    x = np.cumsum(rng.normal(0, 1, 70)) * 0.3 + 0.05 * np.arange(70)        # autocorrelated, with a trend
    t = np.arange(70, dtype=float)
    got = timeseries.sen_mann_kendall(x)
    slope, p = _mk_by_loops(x, t)
    assert got["sen_slope"] == pytest.approx(slope) and got["p_value"] == pytest.approx(p, rel=1e-9)
    assert got["sen_slope"] == pytest.approx(stats.theilslopes(x, t)[0])
    tau = stats.kendalltau(t, x)[0]
    assert got["S"] == pytest.approx(tau * 70 * 69 / 2)                          # S is Kendall's tau times the pairs (no ties)
    assert got["variance_factor"] > 1                                            # autocorrelation inflates the variance
    gaps = np.r_[np.arange(30), np.arange(40, 80)].astype(float)                 # months with a gap: the slope is per month
    got = timeseries.sen_mann_kendall(x, gaps)
    slope, p = _mk_by_loops(x, gaps)
    assert got["sen_slope"] == pytest.approx(slope) and got["p_value"] == pytest.approx(p, rel=1e-9)


def test_the_effective_number_of_pairs_is_pyper_and_petermans():
    rng = np.random.default_rng(5)
    a, b = np.cumsum(rng.normal(size=80)), np.cumsum(rng.normal(size=80))
    assert correlations.effective_n(a, b) == pytest.approx(_neff_by_loops(a, b))
    assert correlations.effective_n(a, b) < 30                                   # two random walks: far fewer than 80
    w1, w2 = rng.normal(size=200), rng.normal(size=200)
    assert correlations.effective_n(w1, w2) > 150                                # white noise: about the months
    res = correlations.spearman_effective(a, b)
    t = res["spearman_r"] * np.sqrt((res["n_eff"] - 2) / (1 - res["spearman_r"] ** 2))
    assert res["p_value"] == pytest.approx(2 * stats.t.sf(abs(t), res["n_eff"] - 2))


# --- the study fields ---------------------------------------------------------------------------------------------------

def test_the_new_fields_have_their_defaults_and_are_validated(tmp_path):
    spec, _, _ = _make(tmp_path)
    s = load_study(spec)
    assert (s.analysis.decomposition, s.analysis.alpha, s.analysis.correlations.response_presmoothing_months) == ("additive", 0.05, None)
    assert s.responses[0].split_date_basis is None
    for bad in ({"decomposition": "stl"}, {"alpha": 0.5}, {"correlations": {"response_presmoothing_months": 1}},
                {"correlations": {"typo": 3}}):
        spec2, _, _ = _make(tmp_path / str(len(str(bad))) / "x", analysis=bad)
        with pytest.raises(StudySpecError):
            load_study(spec2)
    livorno = load_study(Path(__file__).resolve().parent.parent / "examples" / "livorno_paracentrotus" / "study.yaml")
    assert livorno.responses[0].split_date == "2016-06-01"


# --- timeseries ---------------------------------------------------------------------------------------------------------

def test_the_decomposition_and_the_trend_test_are_those_of_independent_code_on_the_written_dataset(tmp_path):
    out = _run(_make(tmp_path))
    state = _states(out)["timeseries"]
    assert state["status"] == "runs" and set(state["files"]) == {*timeseries.TIMESERIES_FILES, timeseries.OBSERVATIONS_FILE}
    dec = pd.read_csv(out / "decomposition.csv", parse_dates=["Datetime"])
    summary = json.loads((out / "timeseries_summary.json").read_text())
    monthly = _monthly(out)
    for col in ("Temperature", "pH", "response"):
        series = monthly[col].dropna().asfreq("MS")
        assert series.notna().all()                                              # no gap in this study: the whole record
        expected = seasonal_decompose(series, model="additive", period=12, extrapolate_trend="freq")
        got = dec[(dec["series"] == col) & (dec["period"] == "all")].set_index("Datetime")
        assert np.allclose(got["trend"], expected.trend) and np.allclose(got["seasonal"], expected.seasonal)
        t = summary["series"][col]["trend_test"]
        deseason = (series - expected.seasonal).to_numpy()
        slope, p = _mk_by_loops(deseason, np.arange(len(deseason), dtype=float))
        assert t["sen_slope_per_decade"] == pytest.approx(slope * 120) and t["p_value"] == pytest.approx(p, rel=1e-9)
    # the declining response has a trend below 0, found; the BH correction is over the series tested
    assert summary["series"]["response"]["trend_test"]["sen_slope_per_decade"] < 0
    ps = [summary["series"][c]["trend_test"]["p_value"] for c in summary["series"]]
    from statsmodels.stats.multitest import multipletests
    expected_bh = list(multipletests(ps, method="fdr_bh")[1])
    assert expected_bh != pytest.approx(ps, rel=1e-6, abs=0)                       # the premise: the correction changes something
    assert [summary["series"][c]["trend_test"]["p_bh"] for c in summary["series"]] == pytest.approx(expected_bh, rel=1e-9, abs=0)
    assert state["tests"] == 4 == summary["trend_tests"]["performed"]


def test_a_response_with_gaps_is_decomposed_only_on_consecutive_months_or_as_the_study_declares(tmp_path):
    out = _run(_make(tmp_path / "a", missing=0.35, seed=2))
    entry = json.loads((out / "timeseries_summary.json").read_text())["series"]["response"]
    assert entry["decomposed"] is False and "longest run of consecutive months" in entry["reason"]
    assert any(n.startswith("the response: not decomposed") for n in _states(out)["timeseries"]["notes"])
    out = _run(_make(tmp_path / "b", missing=0.35, seed=2, imputation=True))
    entry = json.loads((out / "timeseries_summary.json").read_text())["series"]["response"]
    monthly = _monthly(out)
    real = monthly[~monthly["response_imputed"].astype(bool) & monthly["response"].notna()]
    assert entry["decomposed"] and entry["filled_months"] > 0
    assert entry["trend_test"]["n"] == len(real.loc[entry["run"]["first"]:entry["run"]["last"]])      # the measured months only


def test_the_multiplicative_model_is_refused_per_series_with_values_of_zero_or_below(tmp_path):
    case = _make(tmp_path, analysis={"decomposition": "multiplicative"})
    _, inp, _ = case
    ph = pd.read_csv(inp / "ph_monthly.csv")
    ph.loc[5, "pH"] = 0.0
    ph.to_csv(inp / "ph_monthly.csv", index=False)
    out = _run(case)
    s = json.loads((out / "timeseries_summary.json").read_text())
    assert s["model"] == "multiplicative" and s["series"]["Temperature"]["decomposed"]
    assert not s["series"]["pH"]["decomposed"] and "values above 0" in s["series"]["pH"]["reason"]
    # the values of the multiplicative model: a product, and the series without its seasonal part is a ratio
    series = _monthly(out)["Temperature"].dropna().asfreq("MS")
    expected = seasonal_decompose(series, model="multiplicative", period=12, extrapolate_trend="freq")
    got = pd.read_csv(out / "decomposition.csv", parse_dates=["Datetime"])
    got = got[(got["series"] == "Temperature") & (got["period"] == "all")]
    assert np.allclose(got["seasonal"], expected.seasonal) and np.allclose(got["trend"], expected.trend)
    assert np.allclose(got["deseasonalised"], series.to_numpy() / expected.seasonal.to_numpy())
    slope, p = _mk_by_loops(series.to_numpy() / expected.seasonal.to_numpy(), np.arange(len(series), dtype=float))
    assert s["series"]["Temperature"]["trend_test"]["p_value"] == pytest.approx(p, rel=1e-9)


def test_the_pca_needs_two_variables_and_120_complete_months(tmp_path):
    out = _run(_make(tmp_path / "a", years=12))
    pca = json.loads((out / "timeseries_summary.json").read_text())["pca"]
    anomaly = pd.read_csv(out / "pca_anomaly.csv")
    assert pca["performed"] and pca["complete_months"] == 144 and pca["splits"] == (144 - 60) // 12
    assert len(anomaly) == pca["splits"] * 12 == pca["months_scored"]
    # the last block, rebuilt here from the PCA of the months before it
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    order = pca["variables"]
    X = _monthly(out)[order].to_numpy()
    sc = StandardScaler().fit(X[:-12])
    pc = PCA(n_components=0.7).fit(sc.transform(X[:-12]))
    xt = sc.transform(X[-12:])
    err = np.linalg.norm(xt - pc.inverse_transform(pc.transform(xt)), axis=1)
    assert np.allclose(anomaly["reconstruction_error"].to_numpy()[-12:], err)
    out = _run(_make(tmp_path / "b", years=9))
    pca = json.loads((out / "timeseries_summary.json").read_text())["pca"]
    assert not pca["performed"] and "at least 120 complete months" in pca["reason"] and "has 108" in pca["reason"]
    out = _run(_make(tmp_path / "c", environment=("sst_daily",)))
    pca = json.loads((out / "timeseries_summary.json").read_text())["pca"]
    assert not pca["performed"] and "at least 2 environmental variables" in pca["reason"]


def test_the_pca_reads_measured_months_only_and_the_moving_average_only_where_there_is_a_value(tmp_path):
    out = _run(_make(tmp_path, years=16, missing=0.2, seed=6, imputation=True))
    monthly = _monthly(out)
    real = ~monthly["response_imputed"].astype(bool) & monthly["response"].notna()
    filled = monthly["response_imputed"].astype(bool) & monthly["response"].notna()
    assert filled.sum() > 0                                                     # the premise: filled months exist
    complete = real & monthly[["Temperature", "pH", "Salinity"]].notna().all(axis=1)
    pca = json.loads((out / "timeseries_summary.json").read_text())["pca"]
    assert pca["performed"] and pca["complete_months"] == int(complete.sum())
    scored = set(pd.read_csv(out / "pca_anomaly.csv", parse_dates=["Datetime"])["Datetime"])
    assert not scored & set(monthly.index[filled])                             # a filled month is never scored
    shown = pd.read_csv(out / "timeseries_series.csv", parse_dates=["Datetime"]).set_index("Datetime")
    for col in ("response", "Temperature"):
        no_value = shown[col].isna()
        assert no_value.any() or col == "Temperature"
        assert shown.loc[no_value, f"{col}_rolling"].isna().all(), col          # never a value where the series has none
    first, last = shown["response"].first_valid_index(), shown["response"].last_valid_index()
    assert shown["response_rolling"].first_valid_index() >= first and shown["response_rolling"].last_valid_index() <= last


def test_before_after_decompositions_only_with_a_split_date(tmp_path):
    out = _run(_make(tmp_path / "a", split=None))
    dec = pd.read_csv(out / "decomposition.csv")
    assert set(dec["period"]) == {"all"} and "the study declares no split date: no before/after decomposition" in _states(out)["timeseries"]["notes"]
    out = _run(_make(tmp_path / "b", split="2009-01-01"))
    dec = pd.read_csv(out / "decomposition.csv", parse_dates=["Datetime"])
    before = dec[dec["period"] == "before"]
    assert set(dec["period"]) == {"all", "before", "after"} and before["Datetime"].max() < pd.Timestamp("2009-01-01")


def test_timeseries_is_off_when_no_series_has_24_consecutive_months(tmp_path):
    out = _run(_make(tmp_path, missing=0.0))
    frames = study_frames.StudyFrames(full=pd.DataFrame(), real=pd.DataFrame(), events=pd.DataFrame(), mhw_monthly=pd.DataFrame(),
                                      mhw_annual=pd.DataFrame(), sst_daily=pd.DataFrame(), variables=("Temperature",))
    months = pd.date_range("2010-01-01", periods=20, freq="MS")
    full = pd.DataFrame({"Datetime": months, "Temperature": 15.0 + np.arange(20), "response": 1.0 + np.arange(20) % 3,
                         "response_imputed": False})
    frames = study_frames.StudyFrames(**{**frames.__dict__, "full": full, "real": full})
    run = study_frames.StudyRun(spec=load_study(tmp_path / "study" / "study.yaml"), frames=frames, out=tmp_path / "short")
    (tmp_path / "short").mkdir()
    with pytest.raises(study_frames.AnalysisNotApplicable, match="no series has 24 consecutive months"):
        timeseries.run_in_study(run)
    assert not any((tmp_path / "short").iterdir())


# --- correlations -------------------------------------------------------------------------------------------------------

def test_the_trend_correlations_are_those_of_independent_code_with_effective_pairs(tmp_path):
    out = _run(_make(tmp_path))
    pairs = pd.read_csv(out / "corr_pairs.csv")
    monthly = _monthly(out)
    trend = {c: seasonal_decompose(monthly[c].dropna().asfreq("MS"), model="additive", period=12, extrapolate_trend="freq").trend
             for c in ("Temperature", "pH", "response")}
    row = pairs[(pairs["period"] == "all") & (pairs["a"] == "pH") & (pairs["b"] == "response")].iloc[0]
    a, b = trend["pH"].to_numpy(), trend["response"].to_numpy()
    assert row["spearman_r"] == pytest.approx(stats.spearmanr(a, b)[0]) and row["n"] == len(a)
    assert row["n_eff"] == pytest.approx(_neff_by_loops(a, b))
    # three periods (a split date is declared), the heatwave metric raw, no stray series
    assert set(pairs["period"]) == {"all", "before", "after"}
    names = set(pairs["a"]) | set(pairs["b"])
    assert names <= {"Temperature", "pH", "Salinity", "response", "mhw_peak_intensity", "mhw_days"}
    state = _states(out)["correlations"]
    assert state["status"] == "runs" and state["tests"] == int(pairs["p_value"].notna().sum())


def test_a_response_with_gaps_is_left_out_of_the_matrix_with_the_reason_and_kept_when_imputation_is_declared(tmp_path):
    out = _run(_make(tmp_path / "a", missing=0.35, seed=2, split=None))
    s = json.loads((out / "correlations_summary.json").read_text())
    assert not s["periods"]["all"]["series"]["response"]["included"] and list(s["periods"]) == ["all"]
    assert "response" not in set(pd.read_csv(out / "corr_pairs.csv")[["a", "b"]].stack())
    notes = _states(out)["correlations"]["notes"]
    assert "the study declares no split date: the matrix of the whole record only" in notes
    assert any(n.startswith("the response: left out, its longest run of consecutive months is") for n in notes)
    out = _run(_make(tmp_path / "b", missing=0.35, seed=2, split=None, imputation=True))
    assert json.loads((out / "correlations_summary.json").read_text())["periods"]["all"]["series"]["response"]["included"]


def test_the_declared_presmoothing_changes_only_the_response(tmp_path):
    plain = pd.read_csv(_run(_make(tmp_path / "a")) / "corr_pairs.csv")
    smooth_out = _run(_make(tmp_path / "b", analysis={"correlations": {"response_presmoothing_months": 12}}))
    smooth = pd.read_csv(smooth_out / "corr_pairs.csv")
    assert json.loads((smooth_out / "correlations_summary.json").read_text())["response_presmoothing_months"] == 12
    with_r = (plain["a"] == "response") | (plain["b"] == "response")
    assert np.allclose(plain.loc[~with_r, "spearman_r"], smooth.loc[~with_r, "spearman_r"], equal_nan=True)
    assert not np.allclose(plain.loc[with_r, "spearman_r"], smooth.loc[with_r, "spearman_r"])


def test_correlations_are_off_when_no_two_series_have_36_months(tmp_path):
    spec = load_study(_make(tmp_path)[0])
    months = pd.date_range("2010-01-01", periods=30, freq="MS")
    full = pd.DataFrame({"Datetime": months, "Temperature": 15.0 + np.arange(30), "response": 1.0 + np.arange(30) % 3,
                         "response_imputed": False, "mhw_peak_intensity": 0.0, "mhw_days": 0.0})
    frames = study_frames.StudyFrames(full=full, real=full, events=pd.DataFrame(), mhw_monthly=pd.DataFrame(), mhw_annual=pd.DataFrame(),
                                      sst_daily=pd.DataFrame(), variables=("Temperature",))
    (tmp_path / "short").mkdir()
    with pytest.raises(study_frames.AnalysisNotApplicable, match="no two series"):
        correlations.run_in_study(study_frames.StudyRun(spec=spec, frames=frames, out=tmp_path / "short"))
    assert not any((tmp_path / "short").iterdir())


# --- period_split ---------------------------------------------------------------------------------------------------------

def test_the_contrast_is_mann_whitney_on_each_series_own_months_and_on_the_determinations(tmp_path):
    case = _make(tmp_path, missing=0.2, seed=3, basis="estimated_from_this_series", imputation=True)    # filled months are not values
    out = _run(case)
    t = json.loads((out / "period_tests.json").read_text())
    monthly = _monthly(out)
    split = pd.Timestamp("2009-01-01")
    for col, values in (("pH", monthly["pH"]), ("response", monthly.loc[~monthly["response_imputed"].astype(bool), "response"])):
        v = values.dropna()
        a, b = v[v.index < split], v[v.index >= split]
        e = t["series"][col]
        assert e["mannwhitney_p"] == pytest.approx(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
        assert (e["n_pre"], e["n_post"]) == (len(a), len(b)) and e["change_pct"] == pytest.approx(100 * (b.mean() - a.mean()) / abs(a.mean()))
    raw = pd.read_csv(case[1] / "response.csv", parse_dates=["date"])
    a, b = raw.loc[raw["date"] < split, "value"], raw.loc[raw["date"] >= split, "value"]
    assert t["trials"]["mannwhitney_p"] == pytest.approx(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    assert (t["trials"]["n_pre"], t["trials"]["n_post"]) == (len(a), len(b))
    assert t["tests"] == _states(out)["period_split"]["tests"] == len(t["series"]) + 1
    assert "optimistic" in t["basis_text"] and any("optimistic" in n for n in _states(out)["period_split"]["notes"])
    means = pd.read_csv(out / "period_means.csv")
    assert {"mhw_peak_intensity", "mhw_days"} <= set(means["series"])                 # their means, without a test
    dist = pd.read_csv(out / "period_distributions.csv")
    assert set(dist["series"]) == {"Temperature", "pH", "Salinity", "response", "response_trials"}


@pytest.mark.parametrize("adverse, sign", [("decrease", -1), ("increase", 1)])
def test_the_change_toward_the_adverse_direction_follows_the_study(tmp_path, adverse, sign):
    out = _run(_make(tmp_path, adverse=adverse))
    t = json.loads((out / "period_tests.json").read_text())
    for e in (t["series"]["response"], t["trials"]):                         # the monthly series and the determinations
        assert e["change_pct"] < 0 and e["change_toward_adverse_pct"] == pytest.approx(sign * e["change_pct"])
        text = split_panel.contrast_sentence("R", e, "u", response=True, adverse_direction=adverse)
        assert ("toward the adverse direction" in text) == (adverse == "decrease")
    assert "pseudoreplication" in t["trials"]["caveat"] and t["trials"]["months_pre"] < t["trials"]["n_pre"]
    means = pd.read_csv(out / "period_means.csv").set_index("series")
    assert means.loc["response", "change_toward_adverse_pct"] == pytest.approx(sign * means.loc["response", "change_pct"])


def test_without_a_split_date_the_contrast_is_off_and_a_side_too_short_is_said(tmp_path):
    out = _run(_make(tmp_path / "a", split=None))
    s = _states(out)["period_split"]
    assert s["status"] == "not_applicable" and "split date" in s["reasons"][0] and not (out / "period_tests.json").exists()
    out = _run(_make(tmp_path / "b", split="2014-06-01"))                  # 7 months after it, for every series
    s = _states(out)["period_split"]
    assert s["status"] == "not_applicable" and s["reasons"] == ["no series has 12 months on each side of the split date 2014-06-01"]
    assert not (out / "period_tests.json").exists()
    e = period_split._contrast_entry(pd.Series([1.0] * 30), pd.Series([1.0] * 5), None, None, 12, "months")
    assert e == {"tested": False, "n_pre": 30, "n_post": 5, "reason": "30 months before and 5 after; it needs at least 12 on each side"}
    out = _run(_make(tmp_path / "c", granularity="aggregated"))
    assert json.loads((out / "period_tests.json").read_text())["trials"] is None      # one value per month: nothing per determination
    assert "response_trials" not in set(pd.read_csv(out / "period_distributions.csv")["series"])


def test_the_study_label_never_reaches_the_analyses_file(tmp_path):
    out = _run(_make(tmp_path, missing=0.35, seed=2))
    assert "Fertility" not in (out / "analyses.json").read_text()


# --- the panels ---------------------------------------------------------------------------------------------------------

def test_the_trend_sentences_come_from_the_values():
    entry = {"decomposed": True, "run": {"first": "2003-01", "last": "2014-12"},
             "trend_test": {"performed": True, "first": "2003-01", "last": "2014-12", "n": 140, "gaps": 4,
                            "sen_slope_per_decade": -2.5, "p_value": 0.0004, "p_bh": 0.0012}}
    assert ts_panel.trend_sentence("R", entry, "u", 0.05) == (
        "R: the trend changes by -2.5 u per decade over 2003-01–2014-12 (140 measured months, 4 months without a measurement in "
        "between); modified Mann-Kendall p < 0.001, after Benjamini-Hochberg p = 0.0012, below 0.05.")
    assert ts_panel.trend_sentence("T", {"decomposed": False, "reason": "why"}, "", 0.05) == "T: not decomposed (why)."
    summary = {"model": "additive", "alpha": 0.05, "series": {"a": entry, "b": {"decomposed": False}},
               "trend_tests": {"performed": 1, "significant_bh": 1}}
    assert ts_panel.overview(summary).endswith("1 of 1 tested series have a trend with Benjamini-Hochberg p below 0.05.")
    assert ts_panel.overview(summary).startswith("1 of 2 series decomposed (additive model")
    assert ts_panel.pca_sentence({"performed": False, "reason": "too few"}) == "PCA anomaly not computed: too few."


def test_the_correlation_cells_and_sentence_come_from_the_values():
    # descriptive: the cell is r alone, never a mark of significance
    assert corr_panel.cell_text(0.81) == "0.81" and corr_panel.cell_text(-0.2) == "-0.20" and corr_panel.cell_text(float("nan")) == "—"
    pairs = pd.DataFrame({"period": "all", "a": ["A", "A"], "b": ["B", "C"], "n": [100, 90], "spearman_r": [0.9, -0.2],
                          "n_eff": [2.5, 40.0], "p_value": [np.nan, 0.01]})
    assert corr_panel.summary_sentence(pairs, "all") == (
        "2 pairs; effective number of pairs from 2.5 to 40.0 (of 90 to 100 months in common); 1 with too few effective pairs for "
        "a p value. Largest |r|: A and B, r = +0.90 (too few effective pairs for a p value); descriptive, without a correction "
        "for the many pairs.")
    other = pairs.assign(p_value=[0.2, 0.01], n_eff=[12.0, 40.0])
    assert "r = +0.90 (p = 0.2 on 12.0 effective pairs)" in corr_panel.summary_sentence(other, "all")
    fig = corr_panel.heatmap(corr_panel.matrices(other, "all", ["A", "B", "C"]), {"A": "A", "B": "B", "C": "C"})
    assert not any("ns" in t or "*" in t for row in fig.data[0].text for t in row)


def test_the_contrast_sentence_says_the_seasons_when_they_are_mixed():
    e = {"tested": True, "mean_pre": 10.0, "mean_post": 8.0, "median_pre": 10.0, "median_post": 8.0, "n_pre": 20, "n_post": 15,
         "label_pre": "2003-01–2008-12", "label_post": "2009-01–2014-12", "change_pct": -20.0, "change_toward_adverse_pct": 20.0,
         "mannwhitney_p": 0.03, "p_bh": 0.06, "mixes_seasons": True}
    text = split_panel.contrast_sentence("R", e, "u", response=True, adverse_direction="decrease")
    assert text.startswith("R: mean 10 → 8 u (-20.0%, 20.0% toward the adverse direction: the study says a decrease is adverse)")
    assert "Mann-Whitney p = 0.03 (after Benjamini-Hochberg p = 0.06)" in text and "mix different seasons" in text
    flat = split_panel.contrast_sentence("R", {**e, "change_pct": 0.01, "change_toward_adverse_pct": -0.01}, "u", response=True,
                                         adverse_direction="decrease")
    assert "(+0.0%, no change in the adverse direction (the study says a decrease is adverse))" in flat
    # the overview counts the p values after the correction the file declares, not the raw ones
    tests = {"split_date": "2009-01-01", "alpha": 0.05, "basis_text": "b",
             "series": {"x": {**e, "mannwhitney_p": 0.03, "p_bh": 0.06}, "y": {**e, "mannwhitney_p": 0.001, "p_bh": 0.002}}}
    assert split_panel.overview(tests).startswith("Split date 2009-01-01: 2 of 2 series compared, 1 with a Mann-Whitney p below "
                                                  "0.05 after Benjamini-Hochberg")


def test_the_panels_of_the_family_render_from_a_real_run(tmp_path):
    from streamlit.testing.v1 import AppTest
    out = _run(_make(tmp_path, missing=0.2, seed=3, imputation=True))
    script = (f"from pathlib import Path\nimport json\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(out)!r})\nstates = json.loads((out / 'analyses.json').read_text())['analyses']\n"
              f"panels.render_sections(out, states)\n")
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception
    ts = json.loads((out / "timeseries_summary.json").read_text())
    pt = json.loads((out / "period_tests.json").read_text())
    for section, expected in (("Time series", ts_panel.overview(ts)), ("Before / after", split_panel.overview(pt)),
                              ("Correlations", "effective number of pairs")):
        at.radio[0].set_value(section).run()
        assert not at.exception, [e.value for e in at.exception]
        shown = " ".join(str(m.value) for m in at.markdown)
        assert expected in shown, section
        assert "EC50" not in shown and "µg/L" not in shown
    at.radio[0].set_value("Time series").run()
    at.selectbox(key="timeseries_dec_series").set_value("response").run()
    at.radio(key="timeseries_dec_period").set_value("after").run()
    assert not at.exception
    at.radio[0].set_value("Correlations").run()
    at.radio(key="correlations_period").set_value("before").run()
    assert not at.exception


def test_the_three_analyses_are_on_the_path_the_guard_reads():
    from test_run_study import _reachable
    seen, _ = _reachable()
    for needed in [("timeseries", "run_in_study"), ("timeseries", "sen_mann_kendall"), ("timeseries", "pca_anomaly"),
                   ("timeseries", "decompose"), ("correlations", "run_in_study"), ("correlations", "effective_n"),
                   ("period_split", "run_in_study"), ("period_split", "mannwhitney_contrast")]:
        assert needed in seen, needed
