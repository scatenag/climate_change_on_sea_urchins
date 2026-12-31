"""M1.9, family F1 (ADR-0025): the monthly heatwave -> response analyses in the engine, `mhw_analysis` (lagged correlation,
Granger, ARDL) and `mhw_robustness` (the five-check battery), run by `ccsu-run-study` on a study's own dataset, with their
panels. Values are checked against computations written here from the files of the dataset, not against the module."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests

from climate_change_on_sea_urchins import mhw_robustness, run_study
from climate_change_on_sea_urchins.panels import mhw_analysis as lag_panel, mhw_robustness as rob_panel
from climate_change_on_sea_urchins.study_spec import MhwLagsSpec, load_study
from test_run_study import CLOCK, _write_inputs, _write_study  # noqa: F401

VARIABLES = (("salinity_monthly", "Salinity", 38.0), ("o2_monthly", "O2", 230.0), ("ph_monthly", "pH", 8.1),
             ("co2_monthly", "CO2", 400.0))


# --- a synthetic study with heatwaves -------------------------------------------------------------------------------------

def _warm_sst(start, end, seed, spikes=()):
    """A seasonal SST with persistent (AR(1)) anomalies, so that heatwaves happen, and `spikes`: (date, days) of +5 °C."""
    days = pd.date_range(start, end, freq="D")
    rng = np.random.default_rng(seed)
    e, a = rng.normal(0, 0.35, len(days)), np.zeros(len(days))
    for i in range(1, len(days)):
        a[i] = 0.93 * a[i - 1] + e[i]
    t = 15 + 8 * np.sin(2 * np.pi * (days.dayofyear.to_numpy() - 110) / 365.25) + a
    for when, n in spikes:
        at = days.get_loc(pd.Timestamp(when))
        t[at:at + n] += 5.0
    return pd.DataFrame({"Datetime": days.strftime("%Y-%m-%d"), "Temperature": t})


SPIKES = [("2010-07-25", 10), ("2011-08-10", 10), ("2012-07-10", 10), ("2014-08-05", 10), ("2016-07-20", 10),
          ("2018-08-12", 10)]
SST_END = "2019-08-20"         # the last warm season has a month without temperature: that year is not a season


def _long_study(folder: Path, *, adverse="decrease", imputation=False):
    """Twenty years, every monthly variable, a response that falls two months after a warm anomaly, measured every month
    for the first 16 years and with gaps after; short severe spikes in different summers; the SST stops in August of the
    last year."""
    inputs = folder / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    sst = _warm_sst("2000-01-01", SST_END, 5, spikes=SPIKES)
    sst.to_csv(inputs / "sst_daily.csv", index=False)
    months = pd.date_range("2000-01-01", "2019-12-01", freq="MS")
    rng = np.random.default_rng(7)
    for cid, col, base in VARIABLES:
        pd.DataFrame({"Datetime": months, col: base + rng.normal(0, 0.01 * base, len(months))}).to_csv(inputs / f"{cid}.csv", index=False)
    t = pd.Series(sst["Temperature"].to_numpy(), index=pd.to_datetime(sst["Datetime"])).resample("MS").mean()
    anomaly = (t - t.groupby(t.index.month).transform("mean")).reindex(months).shift(2).fillna(0)
    rows = [((m + pd.Timedelta(days=5)).strftime("%Y-%m-%d"), 30 - 2.0 * anomaly.loc[m] + rng.normal(0, 1))
            for k, m in enumerate(months) if not (k > 192 and rng.random() < 0.3)]
    pd.DataFrame(rows, columns=["date", "value"]).to_csv(inputs / "response.csv", index=False)
    d = {"format_version": 2, "id": "f1-long", "description": "synthetic",
         "mhw_climatology": {"baseline_start_year": 2000, "baseline_end_year": 2009},
         "sites": [{"id": "s", "lat": 43.4, "lon": 10.4, "name": "S", "bbox_delta": 0.1}],
         "environment": [{"catalog_id": c} for c in ("sst_daily", *[v[0] for v in VARIABLES])],
         "responses": [{"id": "r", "label": "Fertility", "nature": "index", "adverse_direction": adverse, "unit": "%",
                        "source": {"type": "csv", "file": "response.csv", "temporal_resolution": "month", "granularity": "per_trial",
                                   "column_map": {"date": "date", "value": "value"}},
                        "aggregation": {"period": "month", "method": "mean", "count_field": "n_assays"}}],
         "analysis": {"mhw_lags": {"ml_permutation_repeats": 5, "wavelet_surrogates": 99}}}
    if imputation:
        d["responses"][0]["imputation"] = {"method": "centered_rolling_mean", "window_months": 12, "min_periods": 3, "passes": 1}
    (folder / "study.yaml").write_text(yaml.safe_dump(d, sort_keys=False))
    assert run_study.run_study(folder / "study.yaml", inputs, folder / "out", now=CLOCK) == 0, \
        json.loads((folder / "out" / "progress.json").read_text())["error"]
    return folder / "out"


@pytest.fixture(scope="module")
def long_out(tmp_path_factory):
    return _long_study(tmp_path_factory.mktemp("f1"))


def _states(out):
    return {s["id"]: s for s in json.loads((out / "analyses.json").read_text())["analyses"]}


def _grid(out):
    monthly = pd.read_csv(out / "dataset" / "monthly.csv", parse_dates=["Datetime"])
    mhw = pd.read_csv(out / "dataset" / "mhw_monthly.csv", parse_dates=["Datetime"])
    g = monthly.merge(mhw, on="Datetime", how="left")
    g["real"] = g["response"].where(~g["response_imputed"].astype(bool))
    return g


def _bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    out = np.empty_like(q)
    out[order] = q
    return out


# --- mhw_analysis ---------------------------------------------------------------------------------------------------------

def test_both_analyses_run_in_the_command_with_their_files_and_tests(long_out):
    s = _states(long_out)
    a, b = s["mhw_analysis"], s["mhw_robustness"]
    assert a["status"] == "runs" and b["status"] == "runs"
    assert set(a["files"]) == {"ccf_results.csv", "ccf_results_diff.csv", "granger_results.json", "ardl_response.csv",
                               "mhw_analysis_summary.json"}
    summary = json.loads((long_out / "mhw_analysis_summary.json").read_text())
    assert a["tests"] == summary["tests"]["performed"] == summary["ccf_diff"]["tests"] + summary["granger"]["tests"]
    # four variables and the response; the monthly temperature is left out (it is the SST the heatwaves come from)
    assert summary["ccf_diff"]["tests"] == 5 * 13 and summary["granger"]["tests"] == 5 * 12
    assert summary["tests"]["declared"] == 5 * (13 + 12) and summary["tests"]["not_performed"] == []
    assert json.loads((long_out / "run.json").read_text())["analyses_tests"]["mhw_analysis"] == a["tests"]
    assert not (long_out / "ccf_results_prewhitened.csv").exists()
    assert summary["prewhitening"]["status"] == "not_performed" and any("pre-whitened" in n for n in a["notes"])
    assert "Fertility" not in json.dumps(s)          # analyses.json never carries a word the study wrote


def test_the_monthly_temperature_is_left_out_with_the_reason(long_out):
    summary = json.loads((long_out / "mhw_analysis_summary.json").read_text())
    assert [x["variable"] for x in summary["excluded"]] == ["Temperature"] and "circular" in summary["excluded"][0]["reason"]
    for name in ("ccf_results.csv", "ccf_results_diff.csv"):
        assert set(pd.read_csv(long_out / name)["variable"]) == {"Salinity", "O2", "pH", "CO2", "response"}
    assert "Temperature" not in json.loads((long_out / "granger_results.json").read_text())
    assert any("temperature" in n for n in _states(long_out)["mhw_analysis"]["notes"])


def test_the_response_ccf_on_differences_pairs_only_consecutive_measured_months(long_out):
    g = _grid(long_out)
    got = pd.read_csv(long_out / "ccf_results_diff.csv")
    resp = got[got["variable"] == "response"].set_index("lag")
    d, r = g["mhw_peak_intensity"].to_numpy(), g["real"].to_numpy()
    ps = []
    for k in range(13):
        xs, ys = [], []
        for t in range(k + 1, len(g)):
            vals = (r[t], r[t - 1], d[t - k], d[t - k - 1])
            if not np.isnan(vals).any():
                xs.append(d[t - k] - d[t - k - 1])
                ys.append(r[t] - r[t - 1])
        rho, p = stats.spearmanr(xs, ys)
        assert resp.loc[k, "n"] == len(xs) and resp.loc[k, "spearman_r"] == pytest.approx(rho) and resp.loc[k, "p_value"] == pytest.approx(p)
        ps.append(p)
    assert resp["p_bh"].to_numpy() == pytest.approx(_bh(ps))
    assert resp["r_toward_adverse"].to_numpy() == pytest.approx(-resp["spearman_r"].to_numpy())
    assert resp.loc[2, "p_bh"] < 0.05 and resp.loc[2, "spearman_r"] < 0          # the built-in effect is found where it was put
    assert resp["min_detectable_r"].iloc[0] == pytest.approx(np.tanh(2.8016 / np.sqrt(resp["n"].iloc[0] - 3)), abs=1e-3)
    # and the correction over every test of the table together, next to the one within each variable
    ok = got["p_value"].notna()
    assert got.loc[ok, "p_bh_all"].to_numpy() == pytest.approx(_bh(got.loc[ok, "p_value"]))
    summary = json.loads((long_out / "mhw_analysis_summary.json").read_text())["ccf_diff"]
    assert summary["significant_all"] == int((got["p_bh_all"] < 0.05).sum())
    assert summary["significant_within"] == int((got["p_bh"] < 0.05).sum())


def test_the_levels_are_written_and_descriptive(long_out):
    lev = pd.read_csv(long_out / "ccf_results.csv")
    g = _grid(long_out)
    rho, _ = stats.spearmanr(g["mhw_peak_intensity"].to_numpy()[:-3], g["pH"].to_numpy()[3:], nan_policy="omit")
    assert lev[(lev["variable"] == "pH") & (lev["lag"] == 3)]["spearman_r"].iloc[0] == pytest.approx(rho)
    assert "p_bh" not in lev.columns


def test_granger_runs_on_the_longest_run_of_consecutive_months_with_both_values(long_out):
    g = _grid(long_out)
    summary = json.loads((long_out / "mhw_analysis_summary.json").read_text())["granger"]["variables"]
    st = summary["response"]
    ok = (g["real"].notna() & g["mhw_peak_intensity"].notna()).to_numpy()
    best, start = (0, 0), None
    for i, v in enumerate(ok):
        start = (i if start is None else start) if v else None
        if v and i + 1 - start > best[1] - best[0]:
            best = (start, i + 1)
    run = g.iloc[best[0]:best[1]]
    assert (st["run_start"], st["run_end"], st["months"]) == (f"{run['Datetime'].iloc[0]:%Y-%m}", f"{run['Datetime'].iloc[-1]:%Y-%m}", len(run))
    data = pd.DataFrame({"y": run["real"].diff(), "x": run["mhw_peak_intensity"].diff()}).dropna()
    expected = grangercausalitytests(data[["y", "x"]], maxlag=12)
    got = json.loads((long_out / "granger_results.json").read_text())["response"]
    assert [got["p"][str(k)] for k in range(1, 13)] == pytest.approx([expected[k][0]["ssr_ftest"][1] for k in range(1, 13)])
    assert [got["p_fdr"][str(k)] for k in range(1, 13)] == pytest.approx(_bh([got["p"][str(k)] for k in range(1, 13)]))


def test_the_ardl_cumulative_effect_sums_the_lags_with_its_interval(long_out):
    a = pd.read_csv(long_out / "ardl_response.csv")
    summary = json.loads((long_out / "mhw_analysis_summary.json").read_text())["ardl"]
    assert summary["status"] == "runs" and summary["response_lags"] == 3 and a["n_obs"].iloc[0] == summary["months"]
    assert a["cumul"].to_numpy() == pytest.approx(np.cumsum(a["coef"].to_numpy()))
    assert a["cumul_se"].iloc[0] == pytest.approx(a["se"].iloc[0])
    assert (a["cumul_ci_high"] - a["cumul_ci_low"]).to_numpy() == pytest.approx(2 * 1.96 * a["cumul_se"].to_numpy())
    # refitted here on the period the summary names: the coefficients, and the variance of their sum with the covariances
    from statsmodels.tsa.ardl import ARDL
    g = _grid(long_out)
    run = g[(g["Datetime"] >= summary["run_start"]) & (g["Datetime"] <= f"{summary['run_end']}-01")].reset_index(drop=True)
    assert len(run) == summary["months"] and run["real"].notna().all()
    fit = ARDL(run["real"], lags=3, exog=run[["mhw_peak_intensity"]], order={"mhw_peak_intensity": 12}).fit(cov_type="HC1")
    names = [f"mhw_peak_intensity.L{k}" for k in range(13)]
    assert a["coef"].to_numpy() == pytest.approx(fit.params[names].to_numpy())
    w = np.ones(13)
    assert a["cumul_se"].iloc[-1] == pytest.approx(float(np.sqrt(w @ fit.cov_params().loc[names, names].to_numpy() @ w)))


# --- mhw_robustness -------------------------------------------------------------------------------------------------------

def test_the_battery_runs_its_five_checks_and_counts_its_tests(long_out):
    s = json.loads((long_out / "mhw_robustness_summary.json").read_text())
    assert {k: a["status"] for k, a in s["arms"].items()} == {k: "runs" for k in ("severe", "summer", "ml", "ccm", "wavelet")}
    t = s["tests"]
    assert t["performed"] == s["arms"]["severe"]["tests"] + s["arms"]["summer"]["tests"] + 1 == _states(long_out)["mhw_robustness"]["tests"]
    assert t["declared"] == 13 + 13 + 1
    fam = {f["id"]: f for f in t["families"]}
    assert [fam[k]["performed"] for k in ("severe events: first differences", "warm season", "wavelet coherence")] == \
        [s["arms"]["severe"]["tests"], s["arms"]["summer"]["tests"], 1]
    assert not fam["machine learning"]["inferential"] and not fam["convergent cross mapping"]["inferential"]
    assert t["performed"] + len(t["not_performed"]) == t["declared"]
    assert s["arms"]["severe"]["arima"]["status"] == "not_performed"


def test_the_severe_arm_uses_only_severe_and_extreme_events(long_out):
    ev = pd.read_csv(long_out / "dataset" / "mhw_events.csv")
    sev = ev[ev["category"].isin(["Severe", "Extreme"])]
    summary = json.loads((long_out / "mhw_robustness_summary.json").read_text())
    s = summary["arms"]["severe"]
    assert s["events"] == len(sev) >= 3 and s["months"] == pd.to_datetime(sev["peak_date"]).dt.to_period("M").nunique()
    t = pd.read_csv(long_out / "robustness_severe_ccf.csv")
    ok = t["p_diff"].notna()
    assert t.loc[ok, "p_diff_bh"].to_numpy() == pytest.approx(_bh(t.loc[ok, "p_diff"]))
    assert t["r_diff_toward_adverse"].to_numpy() == pytest.approx(-t["r_diff"].to_numpy(), nan_ok=True)   # adverse: decrease
    # the severe driver, rebuilt here from the events: the largest peak intensity of a Severe or Extreme event in the month
    g = _grid(long_out)
    peak = pd.to_datetime(sev["peak_date"]).dt.to_period("M").dt.to_timestamp()
    drv = g["Datetime"].map(sev.groupby(peak.to_numpy())["intensity_max"].max()).fillna(0.0).where(g["mhw_days"].notna())
    d, r = drv.to_numpy(), g["real"].to_numpy()
    for k in range(13):
        pairs = [(d[t_ - k] - d[t_ - k - 1], r[t_] - r[t_ - 1]) for t_ in range(k + 1, len(g))
                 if not np.isnan([r[t_], r[t_ - 1], d[t_ - k], d[t_ - k - 1]]).any()]
        moving = sum(1 for x, _ in pairs if x != 0)
        row = t[t["lag"] == k].iloc[0]
        assert row["n_diff"] == len(pairs) and row["n_diff_nonzero"] == moving
        if moving >= 10:
            rho, p = stats.spearmanr([x for x, _ in pairs], [y for _, y in pairs])
            assert row["p_diff"] == pytest.approx(p) and row["r_diff"] == pytest.approx(rho)
            assert row["min_detectable_r"] == pytest.approx(np.tanh(2.8016 / np.sqrt(moving - 3)), abs=1e-3)
        else:                       # most months have no severe heatwave: too few pairs where it changes are not a test
            assert np.isnan(row["p_diff"]) and np.isnan(row["r_diff"]) and np.isnan(row["min_detectable_r"])
            assert {"family": "severe events: first differences", "lag": k, "n": len(pairs),
                    "reason": f"{moving} pairs where the severe heatwave value changes, and it needs 10"} in summary["tests"]["not_performed"]
    assert 0 < ok.sum() < 13 and s["tests"] == ok.sum()        # the fixture has lags on both sides of the minimum


def test_the_warm_season_is_the_three_warmest_months_of_the_baseline(long_out):
    g = _grid(long_out)
    base = g[g["Datetime"].dt.year.between(2000, 2009)].groupby(g["Datetime"].dt.month)["Temperature"].mean()
    means = {s: base.loc[[(s - 1 + k) % 12 + 1 for k in range(3)]].mean() for s in range(1, 13)}
    start = max(means, key=means.get)
    arm = json.loads((long_out / "mhw_robustness_summary.json").read_text())["arms"]["summer"]
    assert arm["months"] == [(start - 1 + k) % 12 + 1 for k in range(3)] and "climatology" in arm["months_basis"]
    t = pd.read_csv(long_out / "robustness_summer_temp.csv")
    assert t["p_bh"].to_numpy() == pytest.approx(_bh(t["p"]))
    assert t["r_toward_adverse"].to_numpy() == pytest.approx(-t["r"].to_numpy())             # adverse: decrease
    # one pair per year and lag, counted here: a year counts only with all three months of temperature (the SST stops in
    # August of the last year, so that year is no season) and a measured response `lag` months after the central month
    months = arm["months"]
    assert months == sorted(months)                     # this fixture's season does not cross the new year
    temp = g.set_index("Datetime")["Temperature"]
    detr = temp - temp.rolling(25, center=True, min_periods=12).mean()
    years = [y for y in range(2000, 2020) if all(pd.notna(detr.get(pd.Timestamp(y, m, 1))) for m in months)]
    assert int(SST_END[:4]) not in years
    real = g.set_index("Datetime")["real"]
    for row in t.itertuples():
        n = sum(1 for y in years if pd.notna(real.get(pd.Timestamp(y, months[1], 1) + pd.DateOffset(months=row.lag))))
        assert row.n == n


def test_the_ml_and_wavelet_summaries_come_from_their_values(long_out):
    ml = json.loads((long_out / "robustness_ml_cv_r2.json").read_text())
    assert ml["blocks_improved"] == sum(a > b for a, b in zip(ml["cv_r2_with_mhw"], ml["cv_r2_trend_only"]))
    assert ml["permutation_repeats"] == 5 and "mhw_helps_out_of_sample" not in ml
    w = json.loads((long_out / "robustness_wavelet.json").read_text())
    k = sum(v >= w["observed_mean_coherence"] for v in w["null_stats"])
    assert w["n_surrogates"] == len(w["null_stats"]) == 99 and w["p_value"] == pytest.approx((k + 1) / 100)
    assert w["band_months"] == [2, 8]


def test_a_declared_imputation_changes_no_file_of_either_analysis(long_out, tmp_path):
    # the filled months are not measurements: every part reads only the measured months
    filled = _long_study(tmp_path, imputation=True)
    assert pd.read_csv(filled / "dataset" / "monthly.csv")["response"].notna().sum() > \
        pd.read_csv(long_out / "dataset" / "monthly.csv")["response"].notna().sum()
    states = _states(long_out)
    names = states["mhw_analysis"]["files"] + states["mhw_robustness"]["files"]
    assert len(names) == 5 + 7
    for name in names:
        assert (filled / name).read_bytes() == (long_out / name).read_bytes(), name


def test_a_warm_season_with_a_month_without_temperature_is_left_out():
    months = pd.date_range("2000-01-01", "2014-12-01", freq="MS")
    rng = np.random.default_rng(0)
    full = pd.DataFrame({"Datetime": months, "Temperature": rng.normal(20, 1, len(months)), "response": rng.normal(0, 1, len(months))})
    full.loc[full["Datetime"] == "2010-07-01", "Temperature"] = np.nan
    strict = mhw_robustness.warm_season_ccf(full, full, months=[6, 7, 8], max_lag=2, full_season=True)
    loose = mhw_robustness.warm_season_ccf(full, full, months=[6, 7, 8], max_lag=2, full_season=False)
    assert strict.set_index("lag")["n"].tolist() == [14, 14, 14] and loose.set_index("lag")["n"].tolist() == [15, 15, 15]


def test_the_warm_season_year_of_a_season_across_new_year_is_the_year_of_its_central_month():
    dates = pd.Series(pd.to_datetime(["2010-12-01", "2011-01-01", "2011-02-01", "2011-07-01"]))
    assert mhw_robustness.season_year(dates[:3], [12, 1, 2]).tolist() == [2011, 2011, 2011]
    assert mhw_robustness.season_year(dates[3:], [6, 7, 8]).tolist() == [2011]


# --- off with the reason --------------------------------------------------------------------------------------------------

def test_without_heatwaves_both_are_off_with_the_reason(tmp_path):
    spec = _write_study(tmp_path / "study")
    _write_inputs(tmp_path / "inputs")                  # a smooth SST: no heatwave
    assert run_study.run_study(spec, tmp_path / "inputs", tmp_path / "out", now=CLOCK) == 0
    s = _states(tmp_path / "out")
    for i in ("mhw_analysis", "mhw_robustness"):
        assert s[i]["status"] == "not_applicable" and s[i]["reasons"] == ["it needs at least 5 marine heatwaves, and the study has 0"]
    assert not (tmp_path / "out" / "ccf_results_diff.csv").exists() and not (tmp_path / "out" / "mhw_robustness_summary.json").exists()


def _short(tmp_path, adverse="decrease", name="short", alpha=None, **study_kw):
    spec = _write_study(tmp_path / name, **study_kw)
    d = yaml.safe_load(spec.read_text())
    d["responses"][0]["adverse_direction"] = adverse
    if alpha is not None:
        d.setdefault("analysis", {})["alpha"] = alpha
    spec.write_text(yaml.safe_dump(d, sort_keys=False))
    _write_inputs(tmp_path / f"{name}_in", sst=_warm_sst("2003-01-01", "2008-12-31", 3))
    out = tmp_path / f"{name}_out"
    assert run_study.run_study(spec, tmp_path / f"{name}_in", out, now=CLOCK) == 0
    return out


def test_on_a_short_gappy_response_the_parts_that_need_a_run_are_said_not_performed(tmp_path):
    out = _short(tmp_path)
    s = _states(out)
    assert s["mhw_analysis"]["status"] == "runs"
    summary = json.loads((out / "mhw_analysis_summary.json").read_text())
    assert summary["ardl"]["status"] == "not_performed" and "it needs 85 (5(L+5) with L=12)" in summary["ardl"]["reason"]
    assert summary["granger"]["variables"]["response"]["status"] == "not_performed"
    assert "Temperature" not in summary["granger"]["variables"] and summary["excluded"][0]["variable"] == "Temperature"
    assert {"family": "Granger: response", "lag": None, "n": summary["granger"]["variables"]["response"]["months"],
            "reason": summary["granger"]["variables"]["response"]["reason"]} in summary["tests"]["not_performed"]
    assert not (out / "ardl_response.csv").exists()
    assert s["mhw_robustness"]["status"] == "not_applicable"
    why = s["mhw_robustness"]["reasons"][0]
    for arm in ("severe", "summer", "ml", "ccm", "wavelet"):
        assert f"{arm}: " in why


def test_the_adverse_direction_orients_r_and_nothing_else(tmp_path):
    down, up = _short(tmp_path), _short(tmp_path, adverse="increase", name="up")
    a, b = pd.read_csv(down / "ccf_results_diff.csv"), pd.read_csv(up / "ccf_results_diff.csv")
    assert a["spearman_r"].to_numpy() == pytest.approx(b["spearman_r"].to_numpy(), nan_ok=True)
    resp = b["variable"] == "response"
    assert b.loc[resp, "r_toward_adverse"].to_numpy() == pytest.approx(b.loc[resp, "spearman_r"].to_numpy(), nan_ok=True)
    assert a.loc[resp, "r_toward_adverse"].to_numpy() == pytest.approx(-a.loc[resp, "spearman_r"].to_numpy(), nan_ok=True)
    assert b.loc[~resp, "r_toward_adverse"].isna().all()


def test_the_significance_level_is_the_studys(tmp_path):
    out = _short(tmp_path, alpha=0.1)
    summary = json.loads((out / "mhw_analysis_summary.json").read_text())
    t = pd.read_csv(out / "ccf_results_diff.csv")
    assert summary["alpha"] == 0.1 and summary["ccf_diff"]["significant_within"] == int((t["p_bh"] < 0.1).sum())
    assert [f["significant"] for f in summary["tests"]["families"] if f["id"] == "first differences: response"] == \
        [int((t["p_bh"] < 0.1).sum())]


def test_the_lags_follow_the_study(tmp_path):
    out = _short(tmp_path, max_lag=4)
    t = pd.read_csv(out / "ccf_results_diff.csv")
    assert sorted(t["lag"].unique()) == [0, 1, 2, 3, 4]
    assert json.loads((out / "mhw_analysis_summary.json").read_text())["max_lag_months"] == 4


# --- the study fields -----------------------------------------------------------------------------------------------------

def test_the_fields_of_the_family_have_documented_defaults_and_are_validated():
    d = MhwLagsSpec()
    assert (d.ardl_response_lags, d.warm_season_months, d.ccm_embedding.E, d.ccm_embedding.tau, d.wavelet_band_months,
            d.wavelet_surrogates, d.ml_permutation_repeats) == (3, None, 3, 1, [2, 8], 999, 20)
    assert MhwLagsSpec(warm_season_months=[12, 1, 2]).warm_season_months == [12, 1, 2]
    for bad in ({"warm_season_months": [6, 8, 9]}, {"warm_season_months": [6, 7]}, {"wavelet_band_months": [1, 8]},
                {"wavelet_band_months": [8, 4]}, {"ardl_response_lags": 0}, {"surprise": 1}):
        with pytest.raises(ValueError):
            MhwLagsSpec(**bad)


def test_the_landing_and_the_glossary_say_the_family_runs():
    from climate_change_on_sea_urchins import glossary, landing
    assert {"mhw_analysis", "mhw_robustness"} <= set(landing.ANALYSIS_LINES)
    notes = dict(glossary.terms_with_availability(glossary.SECTION_TERMS))
    for term in ("Granger causality", "ARDL model", "Convergent cross mapping (CCM)", "Wavelet coherence", "Out-of-sample R²"):
        assert glossary.NOT_RUN_NOTE not in notes[term], term


def test_livornos_study_still_loads():
    root = Path(__file__).resolve().parent.parent
    assert load_study(root / "examples" / "livorno_paracentrotus" / "study.yaml").analysis.mhw_lags == MhwLagsSpec()


# --- the panels -----------------------------------------------------------------------------------------------------------

def _diff_rows(rs, ps, pbh, var="response", n=60, pall=None):
    return pd.DataFrame({"variable": var, "lag": range(len(rs)), "spearman_r": rs, "p_value": ps, "p_bh": pbh,
                         "p_bh_all": pbh if pall is None else pall, "n": n, "min_detectable_r": 0.35})


def test_the_lag_sentences_come_from_the_values():
    rows = _diff_rows([-0.1, -0.5, 0.05], [0.4, 0.0001, 0.7], [0.6, 0.0003, 0.7])
    assert lag_panel.headline(rows, "Fertility", "decrease", 0.05) == (
        "1 of 3 lagged correlations on month-to-month changes pass the Benjamini-Hochberg correction within their variable "
        "(α = 0.05); 1 pass it over all 3 tests together. The strongest: Fertility at a lag of 1 month (r = -0.50, corrected "
        "p < 0.001): a stronger heatwave goes with a worse Fertility that many months later.")
    assert "better Fertility" in lag_panel.headline(rows, "Fertility", "increase", 0.05)
    only_within = _diff_rows([-0.1, -0.5, 0.05], [0.4, 0.0001, 0.7], [0.6, 0.0003, 0.7], pall=[0.8, 0.09, 0.9])
    assert lag_panel.headline(only_within, "Fertility", "decrease", 0.05).endswith(
        "; it does not pass the correction over all the tests together.")
    assert "0 pass it over all 3 tests together" in lag_panel.headline(only_within, "Fertility", "decrease", 0.05)
    none = _diff_rows([0.1, 0.2], [0.4, 0.3], [0.4, 0.4])
    assert lag_panel.headline(none, "F", "decrease", 0.05) == (
        "No lag passes the Benjamini-Hochberg correction (α = 0.05) in any of the 2 lagged correlations on month-to-month "
        "changes, neither within each variable nor over all of them together.")
    assert lag_panel.variable_sentence(none, "response", "Fertility", "decrease", 0.05) == (
        "Fertility: no lag passes the correction. With about 60 pairs per lag, only a correlation of about |r| ≥ 0.35 would "
        "be detected 80% of the time: a weaker link cannot be excluded.")
    assert lag_panel.variable_sentence(rows, "pH", "Fertility", "decrease", 0.05).startswith("pH: lag 1 passes the correction")
    ph = _diff_rows([-0.1, -0.5], [0.4, 0.0001], [0.6, 0.0003], var="pH")
    assert lag_panel.headline(ph, "Fertility", "decrease", 0.05).endswith("(r = -0.50, corrected p < 0.001).")


def test_the_granger_and_ardl_sentences_come_from_the_values():
    g = {"pH": {"p": {"1": 0.001, "2": 0.2}, "p_fdr": {"1": 0.002, "2": 0.2}}, "response": {"p": {"1": 0.3}, "p_fdr": {"1": 0.3}}}
    states = {"pH": {"status": "runs"}, "response": {"status": "runs"}, "O2": {"status": "not_performed"}}
    assert lag_panel.granger_sentence(g, states, "Fertility", 0.05) == (
        "Past heatwaves improve the prediction of 1 of 2 variables tested after the correction: pH (lag 1, corrected p = "
        "0.002). Not tested: O2.")
    assert set(lag_panel.granger_table(g, "Fertility")["variable"]) == {"pH", "Fertility"}
    ardl = pd.DataFrame({"lag": [0, 1], "coef": [-1.0, -1.0], "cumul": [-1.0, -2.0], "cumul_ci_low": [-2.0, -3.0],
                         "cumul_ci_high": [0.5, -1.0], "n_obs": 100})
    assert lag_panel.ardl_sentence(ardl, "Fertility", "%", "decrease") == (
        "Summed over lags 0–1, 1 °C more of monthly peak heatwave intensity goes with a change of -2 % in Fertility (100 "
        "months, 95% interval -3 to -1); the interval excludes 0, toward a worse Fertility.")
    assert lag_panel.ardl_sentence(ardl.iloc[:1], "F", "%", "decrease").endswith("the interval includes 0: no cumulative effect is shown.")
    no_se = ardl.assign(cumul_ci_low=np.nan, cumul_ci_high=np.nan)
    assert lag_panel.ardl_sentence(no_se, "F", "%", "decrease").endswith("the 95% interval is not available (a coefficient of "
                                                                         "the sum has no standard error).")


def test_the_battery_verdicts_come_from_the_values():
    t = pd.DataFrame({"lag": [0, 1, 2], "r": [0.1, 0.6, 0.2], "p_bh": [0.5, 0.01, 0.5]})
    assert rob_panel.lag_verdict(t, "r", "p_bh", "F", "increase", 0.05) == \
        "1 of 3 lags pass the correction; the strongest at 1 months (r = +0.60), toward a worse F."
    ml = {"cv_r2_trend_only": [0.1, 0.2], "cv_r2_with_mhw": [0.0, 0.3], "cv_r2_trend_only_mean": 0.15, "cv_r2_with_mhw_mean": 0.15}
    assert rob_panel.ml_verdict(ml).startswith("Adding the heatwave values does not improve") and "better in 1 of 2 blocks" in rob_panel.ml_verdict(ml)
    ccm = pd.DataFrame({"lib_length": [10, 18], "skill_mhw_to_response": [0.1, 0.5], "skill_response_to_mhw": [0.1, 0.2]})
    assert rob_panel.ccm_verdict(ccm).endswith("the pattern expected if heatwaves drove the response (rising, and above the reverse).")
    assert rob_panel.ccm_verdict(ccm.assign(skill_response_to_mhw=0.9)).endswith("(it is not above the reverse).")
    w = {"observed_mean_coherence": 0.5, "null_mean": 0.4, "null_sd": 0.02, "n_surrogates": 99, "p_value": 0.01}
    assert rob_panel.wavelet_verdict(w, 0.05).endswith("above what chance gives.")
    assert rob_panel.wavelet_verdict({**w, "p_value": 0.3}, 0.05).endswith("not distinguishable from chance.")
    assert rob_panel.season_name([12, 1, 2]) == "Dec–Feb"


def test_the_panels_render_from_the_files_of_a_real_run(long_out):
    from streamlit.testing.v1 import AppTest
    script = (f"from pathlib import Path\nimport json\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(long_out)!r})\nstates = json.loads((out / 'analyses.json').read_text())['analyses']\n"
              f"panels.render_sections(out, states)\n")
    at = AppTest.from_string(script, default_timeout=120).run()
    assert "Heatwaves and response" in at.radio[0].options
    at.radio[0].set_value("Heatwaves and response").run()
    assert not at.exception, [e.value for e in at.exception]
    diff = pd.read_csv(long_out / "ccf_results_diff.csv")
    assert lag_panel.headline(diff, "Fertility", "decrease", 0.05) in [i.value for i in at.info]
    shown = " ".join(str(m.value) for m in at.markdown)
    assert "**5 · Wavelet coherence (2–8 months)**" in shown and "Not run" not in " ".join(i.value for i in at.info)
    assert at.selectbox[0].value == "response"
    assert any("left out" in str(c.value) and "temperature" in str(c.value) for c in at.caption)
    at.selectbox[0].set_value("pH").run()
    assert not at.exception
