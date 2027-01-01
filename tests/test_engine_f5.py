"""M1.9, family F5 (dose and chemistry): `thermal_legacy` and `cu_speciation` in the engine of `ccsu-run-study`, with their
panels. Livorno's pipeline is untouched (the golden master says so). Here: synthetic studies end to end, the values against
computations written apart from the code, the cases that turn the analyses off with their reason, the adverse direction, the
sentences of the panels, and the panels drawn from a real run (ADR-0025, M1-9-METODO §12 and §13)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import yaml
from scipy import stats

from climate_change_on_sea_urchins import cu_speciation, run_study
from climate_change_on_sea_urchins.panels import cu_speciation as cu_panel, thermal_legacy as tl_panel
from climate_change_on_sea_urchins.study_spec import StudySpecError, load_study
from test_run_study import CLOCK

ROOT = Path(__file__).resolve().parent.parent
FIRST, LAST, SPLIT = "2000-01-01", "2019-12-31", "2010-01-01"


# --- a 20-year synthetic study on disk ----------------------------------------------------------------------------------

def _sst(seed=0, start=FIRST, end=LAST):
    """Daily SST with a seasonal cycle, a year-to-year offset and a slow warming: the summer peaks differ between years."""
    days = pd.date_range(start, end, freq="D")
    rng = np.random.default_rng(seed)
    years = days.year - days.year.min()
    offset = rng.normal(0, 0.8, years.max() + 1)[years]
    t = 18 + 6 * np.sin(2 * np.pi * (days.dayofyear - 110) / 365.25) + offset + 0.03 * years + rng.normal(0, 0.3, len(days))
    return pd.DataFrame({"Datetime": days, "Temperature": t})


def _dose_by_cumsum(sst, months, window, thr, coverage=1.0):
    """The dose, written apart from the code: a running sum of the daily excess, read at the two ends of each window."""
    s = sst.set_index("Datetime")["Temperature"]
    excess = (s - thr).clip(lower=0)
    have = s.notna().astype(int).cumsum()
    total = excess.fillna(0).cumsum()
    out = []
    for m in months:
        start = m - pd.DateOffset(months=window)
        nominal = (m - start).days
        i0 = total.index.searchsorted(start, side="right") - 1          # the last day <= start
        i1 = total.index.searchsorted(m, side="right") - 1              # the last day <= m
        if i1 < 0:
            out.append(np.nan)
            continue
        days = have.iloc[i1] - (have.iloc[i0] if i0 >= 0 else 0)
        summed = total.iloc[i1] - (total.iloc[i0] if i0 >= 0 else 0)
        out.append(np.nan if days < coverage * nominal else summed * nominal / days / window * 12)
    return np.array(out)


def _mmm(sst, baseline):
    s = sst.set_index("Datetime")["Temperature"]
    s = s[(s.index.year >= baseline[0]) & (s.index.year <= baseline[1])]
    clim = s.resample("MS").mean().groupby(lambda d: d.month).mean()
    return float(clim.max())


def _write(tmp: Path, *, adverse="decrease", unit="ug/L", assay_water="site_natural_seawater", contaminant="copper",
           split=SPLIT, response=None, thermal=None, environment=("sst_daily", "ph_monthly", "salinity_monthly"), sst=None,
           missing=0.2, seed=5, ph_drop=0.06, baseline=(2000, 2009), salinity=38):
    """A study of 20 years with the daily SST, pH and salinity; `response(months, sst)` gives the monthly values."""
    study, inputs = tmp / "study", tmp / "inputs"
    study.mkdir(parents=True, exist_ok=True)
    inputs.mkdir(parents=True, exist_ok=True)
    sst = _sst() if sst is None else sst
    sst.assign(Datetime=sst["Datetime"].dt.strftime("%Y-%m-%d")).to_csv(inputs / "sst_daily.csv", index=False)
    rng = np.random.default_rng(seed)
    months = pd.date_range(FIRST, LAST, freq="MS")
    k = np.arange(len(months))
    pd.DataFrame({"Datetime": months, "pH": 8.12 - ph_drop * k / len(k) + rng.normal(0, 0.005, len(k))}).to_csv(inputs / "ph_monthly.csv", index=False)
    pd.DataFrame({"Datetime": months, "Salinity": salinity + rng.normal(0, 0.2, len(k))}).to_csv(inputs / "salinity_monthly.csv", index=False)
    if response is None:
        response = lambda m, s: 40 - 12 * (m >= pd.Timestamp(split)) + np.random.default_rng(seed + 1).normal(0, 3, len(m))
    values = response(months, sst)
    keep = rng.random(len(months)) > missing
    pd.DataFrame({"date": (months + pd.Timedelta(days=9))[keep].strftime("%Y-%m-%d"), "value": values[keep]}).to_csv(
        inputs / "response.csv", index=False)
    r = {"id": "r", "label": "Fertility", "nature": "toxicological_endpoint", "adverse_direction": adverse, "unit": unit,
         "source": {"type": "csv", "file": "response.csv", "temporal_resolution": "month", "granularity": "per_trial",
                    "column_map": {"date": "date", "value": "value"}},
         "aggregation": {"period": "month", "method": "mean", "count_field": "n_assays"}}
    if split:
        r["split_date"] = split
    if contaminant:
        r["contaminant"] = {"name": contaminant}
    if assay_water:
        r["assay_water"] = assay_water
    d = {"format_version": 2, "id": "f5-study", "description": "synthetic",
         "mhw_climatology": {"baseline_start_year": baseline[0], "baseline_end_year": baseline[1]},
         "sites": [{"id": "s", "lat": 43.43, "lon": 10.40, "name": "Site", "bbox_delta": 0.1}],
         "environment": [{"catalog_id": e} for e in environment], "responses": [r]}
    if thermal is not None:
        d["analysis"] = {"thermal_dose": thermal}
    (study / "study.yaml").write_text(yaml.safe_dump(d, sort_keys=False))
    return study / "study.yaml", inputs, tmp / "out"


def _run(paths):
    spec, inputs, out = paths
    assert run_study.run_study(spec, inputs, out, now=CLOCK) == 0, json.loads((out / "progress.json").read_text())["error"]
    return out


def _states(out):
    return {s["id"]: s for s in json.loads((out / "analyses.json").read_text())["analyses"]}


def _measured(out):
    m = pd.read_csv(out / "dataset" / "monthly.csv", parse_dates=["Datetime"])
    return m[~m["response_imputed"].astype(bool) & m["response"].notna()].reset_index(drop=True)


def _effective_p(a, b):
    """Spearman's p on the effective number of pairs (Pyper & Peterman 1998), written apart from the code: autocorrelations
    of the ranks up to N/5 with the factor N/(N-j), 1/N* = 1/N + (2/N) sum rho_a rho_b, never above N, t test on N*-2."""
    ra, rb = stats.rankdata(a), stats.rankdata(b)
    n = len(ra)
    rho = lambda x, j: n / (n - j) * np.dot(x[:-j] - x.mean(), x[j:] - x.mean()) / np.sum((x - x.mean()) ** 2)
    inv = 1 / n + 2 / n * sum(rho(ra, j) * rho(rb, j) for j in range(1, n // 5 + 1))
    neff = n if inv <= 1 / n else min(n, 1 / inv)
    r = stats.spearmanr(a, b)[0]
    return 2 * stats.t.sf(abs(r * np.sqrt((neff - 2) / (1 - r * r))), neff - 2), neff


def _ar1_fit(y, t, dose):
    return sm.GLSAR(y, sm.add_constant(np.column_stack([t, dose])), rho=1).iterative_fit(maxiter=10)


def _detrended(x, t):
    return x - np.polyval(np.polyfit(t, x, 1), t)


def _dose_driven(sign):
    """A response that moves with the 24-month dose above the MMM (sign -1: lower with more heat)."""
    def response(months, sst):
        thr = _mmm(sst, (2000, 2009))
        dose = np.nan_to_num(_dose_by_cumsum(sst, months, 24, thr), nan=np.nanmean(_dose_by_cumsum(sst, months, 24, thr)))
        return 40 + sign * 0.4 * dose + np.random.default_rng(9).normal(0, 1.0, len(months))
    return response


# --- thermal_legacy ---------------------------------------------------------------------------------------------------------

def test_the_thermal_dose_runs_with_the_mmm_threshold_and_the_values_of_an_independent_computation(tmp_path):
    out = _run(_write(tmp_path))
    s = json.loads((out / "thermal_legacy_summary.json").read_text())
    sst = _sst()
    thr = _mmm(sst, (2000, 2009))
    assert s["threshold_C"] == pytest.approx(thr, abs=1e-9) and s["threshold"]["method"] == "climatology_mmm"
    assert s["windows_months"] == [12, 24, 36] and s["min_window_coverage"] == 1.0 and "ols_covariance" not in s
    real = _measured(out)
    t = (real["Datetime"] - real["Datetime"].min()).dt.days.to_numpy(float)
    y = real["response"].to_numpy()
    series = pd.read_csv(out / "thermal_legacy.csv", parse_dates=["Datetime"])
    rows = {r["window_months"]: r for r in s["per_window"]}
    assert sorted(rows) == [12, 24, 36]
    for w in (12, 24, 36):
        dose = _dose_by_cumsum(sst, real["Datetime"], w, thr)
        assert np.allclose(series[f"dose_{w}m"], dose, equal_nan=True, rtol=1e-9), w
        ok = ~np.isnan(dose)
        assert np.isnan(dose[0]) and ok.sum() == rows[w]["n"]          # the first months: the SST does not cover the window
        rx, ry = _detrended(dose[ok], t[ok]), _detrended(y[ok], t[ok])
        assert rows[w]["detrended_spearman_r"] == pytest.approx(stats.spearmanr(rx, ry)[0], rel=1e-9, abs=0)
        p_eff, neff = _effective_p(rx, ry)
        assert neff < 0.5 * ok.sum()                                        # the premise: autocorrelated, the p changes
        assert rows[w]["detrended_p"] == pytest.approx(p_eff, rel=1e-9, abs=0) and rows[w]["detrended_n_eff"] == pytest.approx(neff)
        fit = _ar1_fit(y[ok], t[ok], dose[ok])
        ols_p = sm.OLS(y[ok], sm.add_constant(np.column_stack([t[ok], dose[ok]]))).fit().pvalues[2]
        assert fit.pvalues[2] != pytest.approx(ols_p, rel=0.05)             # the premise: the AR(1) errors change the p
        assert rows[w]["partial_p_dose_given_time"] == pytest.approx(fit.pvalues[2], rel=1e-9, abs=0)
        assert rows[w]["dose_coef_given_time"] == pytest.approx(fit.params[2], rel=1e-9)
        assert rows[w]["ols_slope_given_time"] == pytest.approx(np.polyfit(rx, ry, 1)[0], rel=1e-6)    # the slope the scatter draws
        assert rows[w]["p_bonferroni"] == pytest.approx(min(1, 3 * rows[w]["detrended_p"]), rel=1e-9, abs=0)
        assert np.allclose(series.loc[ok, f"dose_detrended_{w}m"], rx) and np.allclose(series.loc[ok, f"response_detrended_{w}m"], ry)
    state = _states(out)["thermal_legacy"]
    assert state["status"] == "runs" and state["tests"] == 6 and state["files"] == list(
        ["thermal_legacy.csv", "thermal_legacy_summary.json", "thermal_threshold_sensitivity.csv"])
    assert json.loads((out / "run.json").read_text())["analyses_tests"]["thermal_legacy"] == 6
    sens = pd.read_csv(out / "thermal_threshold_sensitivity.csv")
    assert len(sens) == 15 and sorted(sens["offset_degC"].unique()) == [-2, -1, 0, 1, 2]
    primary = sens[sens["is_primary_threshold"]].set_index("window_months")["detrended_spearman_r"]
    assert all(primary[w] == pytest.approx(rows[w]["detrended_spearman_r"]) for w in (12, 24, 36))
    # a threshold other than the chosen one, against its own dose computed apart
    row = sens[(sens["window_months"] == 24) & (sens["offset_degC"] == 1)].iloc[0]
    dose = _dose_by_cumsum(sst, real["Datetime"], 24, thr + 1)
    ok = ~np.isnan(dose)
    assert row["threshold_C"] == pytest.approx(thr + 1)
    assert row["detrended_spearman_r"] == pytest.approx(stats.spearmanr(_detrended(dose[ok], t[ok]), _detrended(y[ok], t[ok]))[0], rel=1e-9)
    assert row["partial_p_dose_given_time"] == pytest.approx(_ar1_fit(y[ok], t[ok], dose[ok]).pvalues[2], rel=1e-9, abs=0)


def test_a_declared_threshold_replaces_the_mmm_and_its_source_stays_out_of_the_analyses_file(tmp_path):
    thermal = {"threshold": {"method": "declared", "value_degC": 23.5, "source": "Some et al. <b>2020</b>"}, "windows_months": [24]}
    out = _run(_write(tmp_path, thermal=thermal))
    s = json.loads((out / "thermal_legacy_summary.json").read_text())
    assert s["threshold_C"] == 23.5 and s["threshold"] == {"method": "declared", "value_degC": 23.5, "source": "Some et al. <b>2020</b>"}
    real = _measured(out)
    dose = _dose_by_cumsum(_sst(), real["Datetime"], 24, 23.5)
    ok = ~np.isnan(dose)
    t = (real["Datetime"] - real["Datetime"].min()).dt.days.to_numpy(float)
    fit = _ar1_fit(real["response"].to_numpy()[ok], t[ok], dose[ok])
    assert s["per_window"][0]["partial_p_dose_given_time"] == pytest.approx(fit.pvalues[2], rel=1e-9, abs=0)
    assert "Some et al" not in (out / "analyses.json").read_text() and _states(out)["thermal_legacy"]["tests"] == 2


def test_a_window_the_sst_does_not_cover_for_enough_months_is_not_tested_and_said(tmp_path):
    sst = _sst()
    sst = sst[sst["Datetime"] >= "2015-01-01"].reset_index(drop=True)      # five years: a 48-month window is covered in 2019 only
    out = _run(_write(tmp_path, sst=sst, baseline=(2015, 2019), thermal={"windows_months": [12, 48]}))
    s = json.loads((out / "thermal_legacy_summary.json").read_text())
    real = _measured(out)
    n48 = int(((real["Datetime"] >= "2019-01-01")).sum())
    assert 0 < n48 < 30                                                       # the premise: some months, not enough
    assert s["windows_tested"] == [12] and s["windows_not_tested"] == [
        {"window_months": 48, "n": n48, "reason": f"fewer than 30 measured months with the window covered by the daily SST ({n48})"}]
    assert s["tests"]["declared"] == 4 and s["tests"]["performed"] == 2
    assert any(n.startswith("Window of 48 months not tested: fewer than 30") for n in _states(out)["thermal_legacy"]["notes"])
    series = pd.read_csv(out / "thermal_legacy.csv", parse_dates=["Datetime"])
    assert series.loc[series["Datetime"] < "2016-01-01", "dose_12m"].isna().all()       # 2015-01: its window starts before the SST


def test_a_threshold_the_sst_never_reaches_turns_the_dose_off_with_the_reason_and_writes_nothing(tmp_path):
    out = _run(_write(tmp_path, thermal={"threshold": {"method": "declared", "value_degC": 35.0, "source": "x"}}))
    state = _states(out)["thermal_legacy"]
    assert state["status"] == "not_applicable"
    assert state["reasons"] == ["the daily SST goes above the threshold (35.00 °C) in 0 heatwave year(s) of the period the windows cover, "
                                "fewer than 2: the dose would be 0 almost everywhere"]
    assert not any((out / f).exists() for f in ("thermal_legacy.csv", "thermal_legacy_summary.json", "thermal_threshold_sensitivity.csv"))


def test_too_few_measured_months_turn_the_dose_off(tmp_path):
    out = _run(_write(tmp_path, missing=0.9))
    state = _states(out)["thermal_legacy"]
    assert state["status"] == "not_applicable" and state["reasons"][0].startswith("it needs at least 30 months with a measured response")


def test_more_heat_counts_against_the_response_in_the_direction_the_study_calls_worse(tmp_path):
    falling = _run(_write(tmp_path / "c", adverse="decrease", response=_dose_driven(-1)))
    assert 24 in json.loads((falling / "thermal_legacy_summary.json").read_text())["windows_robust"]    # the dose it was built from
    rising = _run(_write(tmp_path / "a", adverse="increase", response=_dose_driven(+1)))
    up = json.loads((rising / "thermal_legacy_summary.json").read_text())
    assert 24 in up["windows_robust"] and up["windows_opposite_direction"] == []
    sens = pd.read_csv(rising / "thermal_threshold_sensitivity.csv").set_index(["window_months", "offset_degC"])
    assert sens.loc[(24, 0), "bonferroni_survives"]                         # the sensitivity reads the same direction
    # the same rising response, declared as worse when lower: more heat goes with a better response, nothing is robust
    wrong = _run(_write(tmp_path / "b", adverse="decrease", response=_dose_driven(+1)))
    s = json.loads((wrong / "thermal_legacy_summary.json").read_text())
    assert s["windows_robust"] == [] and s["windows_suggestive_rank_only"] == []
    assert min(r["p_bonferroni"] for r in s["per_window"]) < 0.05           # significant, but the other way: said as such
    assert 24 in s["windows_opposite_direction"] and 24 not in s["windows_not_surviving"]
    assert s["verdict"] == "significant_in_the_opposite_direction"
    assert not pd.read_csv(wrong / "thermal_threshold_sensitivity.csv")["bonferroni_survives"].any()
    assert any(n.startswith("Significant in the opposite direction") for n in _states(wrong)["thermal_legacy"]["notes"])


def test_under_an_autocorrelated_null_the_two_tests_reject_about_alpha():
    """300 studies with a response that has a trend and AR(1) noise (phi 0.6), independent of the SST, 20% of the months
    missing, the 24-month dose above the MMM: each test rejects at 0.05 in at most 10% of them (Livorno's ordinary tests
    reject in about a quarter, HAC in about 15%)."""
    from climate_change_on_sea_urchins import thermal_legacy
    rng = np.random.default_rng(1)
    days = pd.date_range("2000-01-01", "2019-12-31", freq="D")
    years = days.year - days.year.min()
    months = pd.Series(pd.date_range("2003-01-01", "2019-12-01", freq="MS"))
    reps, rank, partial = 300, 0, 0
    for _ in range(reps):
        temp = (18 + 6 * np.sin(2 * np.pi * (days.dayofyear - 110) / 365.25) + rng.normal(0, 0.8, years.max() + 1)[years]
                + 0.03 * years + rng.normal(0, 0.3, len(days)))
        sst = pd.DataFrame({"Datetime": days, "Temperature": temp})
        e = np.zeros(len(months))
        for k in range(1, len(months)):
            e[k] = 0.6 * e[k - 1] + rng.normal()
        keep = rng.random(len(months)) > 0.2
        m, y = months[keep].reset_index(drop=True), (40 - 0.02 * np.arange(len(months)) + 2 * e)[keep]
        dose = _dose_by_cumsum(sst, m, 24, _mmm(sst, (2000, 2009)))
        r = thermal_legacy.engine_tests(dose, y, (m - m.min()).dt.days.to_numpy(float))
        rank += r["detrended_p"] < 0.05
        partial += r["partial_p_dose_given_time"] < 0.05
    assert rank / reps <= 0.10 and partial / reps <= 0.10, (rank / reps, partial / reps)


# --- cu_speciation ---------------------------------------------------------------------------------------------------------

def test_the_speciation_runs_under_its_conditions_with_the_values_of_an_independent_computation(tmp_path):
    out = _run(_write(tmp_path))
    s = json.loads((out / "cu_speciation_summary.json").read_text())
    m = _measured(out)
    m = m.dropna(subset=["pH", "Temperature", "Salinity"])
    pre, post = m["Datetime"] < pd.Timestamp(SPLIT), m["Datetime"] >= pd.Timestamp(SPLIT)
    co3 = cu_speciation.carbonate_ion(m["pH"].to_numpy(), m["Temperature"].to_numpy(), m["Salinity"].to_numpy())
    amp = co3[pre].mean() / co3
    lit = np.exp(np.log(2.3) / -0.4 * (m["pH"].to_numpy() - m.loc[pre, "pH"].mean()))
    y = m["response"].to_numpy()
    decline = lambda v: (v[pre].mean() - v[post].mean()) / v[pre].mean() * 100
    nominal = decline(y)
    assert s["response_decline_nominal_pct"] == pytest.approx(nominal)
    assert s["geochemical_share_carbonate_pct"] == pytest.approx((nominal - decline(y * amp)) / nominal * 100)
    assert s["geochemical_share_literature_pct"] == pytest.approx((nominal - decline(y * lit)) / nominal * 100)
    assert s["delta_pH"] == pytest.approx(m.loc[post, "pH"].mean() - m.loc[pre, "pH"].mean())
    assert s["n_pre"] == pre.sum() and s["n_post"] == post.sum()
    p_lit = stats.mannwhitneyu((y * lit)[pre], (y * lit)[post], alternative="greater").pvalue
    assert s["biological_residual_mannwhitney_p_literature"] == pytest.approx(p_lit, rel=1e-9, abs=0)            # tiny p: relative only
    assert s["biological_residual_mannwhitney_p_literature_bonferroni"] == pytest.approx(min(1, 2 * p_lit), rel=1e-9, abs=0)
    p_carb = stats.mannwhitneyu((y * amp)[pre], (y * amp)[post], alternative="greater").pvalue
    assert s["biological_residual_mannwhitney_p_bonferroni"] == pytest.approx(min(1, 2 * p_carb), rel=1e-9, abs=0)
    assert s["share_reported"] is True and s["fCu_amplification_post_literature"] == pytest.approx(lit[post].mean())
    assert s["nominal_decline_mannwhitney_p"] == pytest.approx(stats.mannwhitneyu(y[pre], y[post], alternative="greater").pvalue, rel=1e-9, abs=0)
    assert s["means_before_after"]["nominal"] == pytest.approx([y[pre].mean(), y[post].mean()])
    assert s["geochemical_share_literature_pct"] > 0                       # the pH falls: more free copper, part of the decline
    table = pd.read_csv(out / "cu_speciation_decomposition.csv")
    assert np.allclose(table["Fertility_bio_lit"], y * lit) and np.allclose(table["fCu_amplification"], amp)
    state = _states(out)["cu_speciation"]
    assert state["status"] == "runs" and state["tests"] == 3


@pytest.mark.parametrize("change, reason", [
    (dict(adverse="increase"), "this study declares that a higher value is worse"),
    (dict(unit="ppb"), "the unit of the response is ppb, ppm or ppt"),
    (dict(unit="1"), "the unit of the response is not a concentration this version recognises"),
    (dict(assay_water=None), "the study does not declare in which water the assays were run (assay_water)"),
    (dict(assay_water="artificial_seawater"), "the assays were run in artificial seawater"),
    (dict(assay_water="other_natural_seawater"), "the assays were run in natural seawater from elsewhere"),
    (dict(split="2019-06-01"), "it needs at least 12 measured months with pH, temperature and salinity on each side of the split date"),
    (dict(salinity=15), "the carbonate constants (Lueker et al. 2000) hold for salinity 19–43 and temperature 2–35 °C, and "),
])
def test_the_speciation_is_off_with_its_reason_and_writes_nothing(tmp_path, change, reason):
    out = _run(_write(tmp_path, **change))
    state = _states(out)["cu_speciation"]
    assert state["status"] == "not_applicable" and reason in state["reasons"][0], state
    assert not (out / "cu_speciation_summary.json").exists() and not (out / "cu_speciation_decomposition.csv").exists()


def test_without_a_decline_the_chemistry_is_reported_and_only_the_share_is_withheld(tmp_path):
    out = _run(_write(tmp_path, response=lambda m, s: 40 + 8 * (m >= pd.Timestamp(SPLIT)) + np.random.default_rng(2).normal(0, 3, len(m))))
    state = _states(out)["cu_speciation"]
    assert state["status"] == "runs" and state["tests"] == 1
    s = json.loads((out / "cu_speciation_summary.json").read_text())
    assert s["share_reported"] is False and s["response_decline_nominal_pct"] < 0
    for k in ("geochemical_share_literature_pct", "geochemical_share_carbonate_pct", "response_decline_corrected_literature_pct",
              "biological_residual_mannwhitney_p_literature_bonferroni"):
        assert s[k] is None, k
    assert s["delta_pH"] < 0 and s["fCu_amplification_post_literature"] > 1 and s["CO3_post_umol_kg"] < s["CO3_pre_umol_kg"]
    table = pd.read_csv(out / "cu_speciation_decomposition.csv")
    assert np.allclose(table["Fertility_bio_lit"], table["Fertility"] * table["fCu_amplification_lit"])
    assert any("are not reported; the chemistry and the corrected series are" in n for n in state["notes"])
    assert "does not fall after the split date (+" in cu_panel.sentence(s, "Fertility")


def test_a_decline_whose_p_is_not_below_alpha_is_still_shared_out(tmp_path):
    weak = lambda m, s: 40 - 1.2 * (m >= pd.Timestamp(SPLIT)) + np.random.default_rng(4).normal(0, 3, len(m))
    out = _run(_write(tmp_path, response=weak))
    s = json.loads((out / "cu_speciation_summary.json").read_text())
    assert s["nominal_decline_mannwhitney_p"] > 0.05 and s["response_decline_nominal_pct"] > 0      # the premise
    assert s["share_reported"] is True and _states(out)["cu_speciation"]["tests"] == 3
    text = cu_panel.sentence(s, "Fertility")
    assert "does not" not in text and "decline of Fertility" in text


def test_the_unit_is_recognised_after_normalisation_and_never_repeated_in_the_reason():
    for unit in ("µg/l", "μg/L", "ug / L", "nM", "mg/kg", "umol/L", "µg L-1", "µg·L⁻¹", "ugL-1", "umol/kg", "nmol/kg", "nmol kg-1"):
        assert cu_speciation.unit_problem(unit) is None, unit
    for unit in ("PPM", "ppb", " ppt "):
        assert cu_speciation.unit_problem(unit).startswith("the unit of the response is ppb, ppm or ppt, which do not say "
                                                           "whether it is mass per mass or mass per volume"), unit
    for unit in ("weird<b>", "%", "ug/L/d", "u g"):
        assert "not a concentration" in cu_speciation.unit_problem(unit) and unit.strip() not in cu_speciation.unit_problem(unit), unit


# --- the study fields ----------------------------------------------------------------------------------------------------------

def test_the_thermal_dose_fields_have_documented_defaults_and_are_validated(tmp_path):
    spec, _, _ = _write(tmp_path)
    d = load_study(spec).analysis.thermal_dose
    assert (d.threshold.method, d.threshold.offset_degC) == ("climatology_mmm", 0.0)
    assert d.windows_months == [12, 24, 36] and d.min_window_coverage == 1.0
    assert d.sensitivity_offsets_degC == [-2, -1, 0, 1, 2]
    for bad in ({"windows_months": [12, 12]}, {"windows_months": [0]}, {"windows_months": [18]}, {"windows_months": [12, 30]},
                {"min_window_coverage": 0.3}, {"sensitivity_offsets_degC": [-1, 1]},
                {"threshold": {"method": "declared", "value_degC": 24}}, {"threshold": {"method": "species"}},
                {"ols_covariance": "HAC"}, {"typo": 1}):
        spec, _, _ = _write(tmp_path / str(abs(hash(json.dumps(bad)))), thermal=bad)
        with pytest.raises(StudySpecError):
            load_study(spec)


def test_the_assay_water_is_one_of_three_values_and_livorno_declares_none():
    livorno = load_study(ROOT / "examples" / "livorno_paracentrotus" / "study.yaml")
    assert livorno.responses[0].assay_water is None
    assert livorno.analysis.thermal_dose.threshold.method == "climatology_mmm"     # format 1 loads unchanged, with the defaults
    d = yaml.safe_load((ROOT / "examples" / "livorno_paracentrotus" / "study.yaml").read_text())
    d["responses"][0]["assay_water"] = "tap water"
    from climate_change_on_sea_urchins.study_spec import StudySpec
    with pytest.raises(Exception):
        StudySpec.model_validate(d)


def _windows_res(rows):
    """A per-window table as `run_in_study` builds it: (window, rank r, rank p, partial coefficient, partial p)."""
    return pd.DataFrame([{"window_months": w, "detrended_spearman_r": r, "detrended_p": p, "dose_coef_given_time": c,
                          "partial_p_dose_given_time": q} for w, r, p, c, q in rows])


@pytest.mark.parametrize("rows, expected", [
    # (window, rank r, rank p, partial coefficient, partial p); adverse = decrease (sign -1); three windows: Bonferroni x3
    ([(12, -0.3, 1e-4, -0.2, 1e-4), (24, -0.3, 1e-4, -0.2, 1e-4), (36, -0.3, 1e-4, -0.2, 1e-4)], "robust_in_every_window"),
    ([(12, -0.3, 1e-4, -0.2, 1e-4), (24, -0.1, 0.5, -0.1, 0.5), (36, -0.1, 0.5, -0.1, 0.5)], "robust_in_some_windows"),
    ([(12, -0.3, 1e-4, -0.2, 0.5), (24, -0.1, 0.5, -0.1, 0.5), (36, -0.1, 0.5, -0.1, 0.5)], "rank_test_only"),
    ([(12, -0.1, 0.5, -0.2, 1e-4), (24, -0.1, 0.5, -0.1, 0.5), (36, -0.1, 0.5, -0.1, 0.5)], "partial_test_only"),
    ([(12, -0.3, 1e-4, -0.2, 0.5), (24, -0.1, 0.5, -0.2, 1e-4), (36, -0.1, 0.5, -0.1, 0.5)], "one_test_only"),
    ([(12, -0.3, 1e-4, -0.2, 1e-4), (24, 0.3, 1e-4, 0.2, 1e-4), (36, -0.1, 0.5, -0.1, 0.5)], "mixed_directions"),
    ([(12, -0.1, 0.5, -0.2, 1e-4), (24, 0.3, 1e-4, 0.2, 0.5), (36, -0.1, 0.5, -0.1, 0.5)], "mixed_directions"),
    ([(12, 0.3, 1e-4, 0.2, 1e-4), (24, -0.1, 0.5, -0.1, 0.5), (36, -0.1, 0.5, -0.1, 0.5)], "significant_in_the_opposite_direction"),
    ([(12, 0.1, 0.5, -0.2, 1e-4), (24, -0.1, 0.5, -0.1, 0.5), (36, -0.1, 0.5, -0.1, 0.5)], "tests_disagree_in_sign"),
    # one test significant each way in the same window: opposite, never also a disagreement
    ([(12, -0.3, 1e-4, 0.2, 1e-4), (24, -0.1, 0.5, -0.1, 0.5), (36, -0.1, 0.5, -0.1, 0.5)], "significant_in_the_opposite_direction"),
    # an estimate of exactly 0 is not "the other way": the window is among "neither"
    ([(12, 0.0, 0.5, -0.2, 1e-4), (24, -0.1, 0.5, -0.1, 0.5), (36, -0.1, 0.5, -0.1, 0.5)], "no_window_significant"),
    ([(12, -0.1, 0.5, -0.1, 0.5), (24, -0.1, 0.5, -0.1, 0.5), (36, -0.1, 0.5, -0.1, 0.5)], "no_window_significant"),
])
def test_the_verdict_of_the_dose_names_every_case_of_the_two_tests(rows, expected):
    # ADR-0025, N2 of 31/12: a window where only the partial test holds is said (it was counted among "neither"), so is one where
    # a test holds and the other's estimate goes the other way, and a verdict with windows in both directions is "mixed".
    from climate_change_on_sea_urchins import thermal_legacy
    c = thermal_legacy.engine_classify(_windows_res(rows), -1, 0.05)
    assert c["verdict"] == expected
    buckets = [c[k] for k in ("windows_robust", "windows_suggestive_rank_only", "windows_partial_only",
                              "windows_opposite_direction", "windows_sign_disagreement", "windows_not_surviving")]
    assert sorted(w for b in buckets for w in b) == [12, 24, 36]          # every window in exactly one bucket


def test_a_window_where_only_the_partial_test_holds_is_said_as_such():
    from climate_change_on_sea_urchins import thermal_legacy
    c = thermal_legacy.engine_classify(_windows_res([(12, -0.1, 0.5, -0.2, 1e-4), (24, -0.1, 0.5, -0.1, 0.5)]), -1, 0.05)
    assert c["windows_partial_only"] == [12] and 12 not in c["windows_not_surviving"]
    # the same with the study's adverse direction the other way: more heat with a higher response is now the worse one
    c = thermal_legacy.engine_classify(_windows_res([(12, 0.1, 0.5, 0.2, 1e-4), (24, 0.1, 0.5, 0.1, 0.5)]), +1, 0.05)
    assert c["windows_partial_only"] == [12] and c["verdict"] == "partial_test_only"


# --- the panels ---------------------------------------------------------------------------------------------------------------

def _tl_summary(**kw):
    rows = [{"window_months": w, "n": 100, "detrended_spearman_r": r, "detrended_p": p, "p_fdr": p, "p_bonferroni": min(1, 3 * p),
             "delta_r2": 0.01, "partial_p_dose_given_time": p, "partial_p_fdr": p, "partial_p_bonferroni": min(1, 3 * p),
             "dose_time_collinearity": 0.5, "vif": 1.33, "dose_coef_given_time": -0.1, "ols_slope_given_time": -0.1,
             "detrended_n_eff": 40.0, "ar1_rho": 0.3}
            for w, r, p in ((12, -0.2, 0.01), (24, -0.3, 0.001), (36, -0.1, 0.4))]
    s = {"threshold_C": 23.456, "threshold": {"method": "climatology_mmm", "offset_degC": 0.0, "baseline": [2000, 2009],
                                               "warmest_month": 8},
         "adverse_direction": "decrease", "windows_robust": [24], "windows_suggestive_rank_only": [12],
         "windows_opposite_direction": [], "windows_not_surviving": [36], "per_window": rows, "alpha": 0.05}
    s.update(kw)
    return s


def test_the_thermal_dose_sentence_and_table_come_from_the_values():
    s = _tl_summary()
    text = tl_panel.sentence(s)
    assert text.startswith("Heat dose above 23.5 °C: the mean of the warmest month (August) in the 2000–2009 climatology of the "
                           "site. It is a threshold of the site, not a known limit of the species.")
    assert "with a lower response" in text
    assert text.endswith("Both tests agree after correcting for the windows: 24 months; rank test only: 12 months; neither: 36 months. "
                         "One test alone is not a significant result: each test is corrected on its own.")
    up = tl_panel.sentence(_tl_summary(adverse_direction="increase", windows_robust=[], windows_suggestive_rank_only=[],
                                       windows_not_surviving=[12, 24, 36]))
    assert "with a higher response" in up and up.endswith("Both tests agree after correcting for the windows: none; rank test "
                                                          "only: none; neither: 12 months, 24 months, 36 months.")
    declared = tl_panel.sentence(_tl_summary(threshold={"method": "declared", "value_degC": 24, "source": "A [b](http://x) *c*"},
                                             threshold_C=24.0))
    assert "24.0 °C, declared by the study (source: A \\[b\\]\\(http://x\\) \\*c\\*)" in declared
    assert tl_panel.plain("Title\n===\nx") == "Title \\=\\=\\= x"                  # no line break, no setext heading
    other = _tl_summary(windows_robust=[], windows_suggestive_rank_only=[], windows_opposite_direction=[24],
                        windows_not_surviving=[12, 36])
    assert tl_panel.sentence(other).endswith("rank test only: none; significant in the opposite direction, more heat with a "
                                             "better response: 24 months; neither: 12 months, 36 months.")
    assert tl_panel.status_of(other)[24] == tl_panel.OPPOSITE
    assert tl_panel.status_of(s) == {12: tl_panel.RANK_ONLY, 24: tl_panel.ROBUST, 36: tl_panel.NEITHER}
    assert tl_panel.window_table(s)["status"].tolist() == [tl_panel.RANK_ONLY, tl_panel.ROBUST, tl_panel.NEITHER]
    assert tl_panel.best_window(s) == 24
    assert tl_panel.best_window(_tl_summary(windows_robust=[], windows_suggestive_rank_only=[])) == 24     # smallest p of all
    assert tl_panel.best_window(_tl_summary(windows_robust=[], windows_suggestive_rank_only=[12])) == 12


def test_the_panel_says_the_partial_only_and_the_disagreeing_windows():
    s = _tl_summary(windows_robust=[], windows_suggestive_rank_only=[], windows_partial_only=[24], windows_sign_disagreement=[12],
                    windows_not_surviving=[36], verdict="partial_test_only")
    text = tl_panel.sentence(s)
    assert "partial test only: 24 months; " in text and "the other's estimate goes the other way: 12 months; " in text
    assert text.endswith("neither: 36 months. One test alone is not a significant result: each test is corrected on its own.")
    assert tl_panel.status_of(s) == {12: tl_panel.DISAGREE, 24: tl_panel.PARTIAL_ONLY, 36: tl_panel.NEITHER}
    assert tl_panel.best_window(s) == 24 and tl_panel.glance_note(s) == "rank test only: 0; partial test only: 1"
    assert tl_panel.best_window(_tl_summary(windows_robust=[], windows_suggestive_rank_only=[], windows_partial_only=[12],
                                            windows_not_surviving=[24, 36])) == 12     # not the smallest p of all (24)
    assert tl_panel.STATUS_COLORS[tl_panel.DISAGREE] != tl_panel.STATUS_COLORS[tl_panel.NEITHER]
    only_disagree = _tl_summary(windows_robust=[], windows_suggestive_rank_only=[], windows_sign_disagreement=[24],
                                windows_not_surviving=[12, 36])
    assert tl_panel.sentence(only_disagree).endswith("One test alone is not a significant result: each test is corrected on its own.")
    mixed = _tl_summary(windows_opposite_direction=[36], windows_not_surviving=[], verdict="mixed_directions")
    assert tl_panel.sentence(mixed).endswith("Windows go in both directions: they are nested, so read them as a warning.")
    old = _tl_summary()                                                     # a run written before 31/12: no new lists
    assert "partial test only" not in tl_panel.sentence(old) and tl_panel.status_of(old)[12] == tl_panel.RANK_ONLY


def _cu_summary(**kw):
    s = {"pH_pre_mean": 8.11, "pH_post_mean": 8.08, "delta_pH": -0.03, "geochemical_share_literature_pct": 13.2,
         "geochemical_share_carbonate_pct": 9.6, "response_decline_nominal_pct": 30.0, "response_decline_corrected_literature_pct": 26.04,
         "response_decline_corrected_carbonate_pct": 27.1, "biological_residual_mannwhitney_p": 1e-5,
         "biological_residual_mannwhitney_p_literature": 2e-5, "biological_residual_mannwhitney_p_bonferroni": 2e-5,
         "biological_residual_mannwhitney_p_literature_bonferroni": 4e-5, "share_reported": True,
         "fCu_amplification_post_literature": 1.071, "nominal_decline_mannwhitney_p": 3e-4}
    s.update(kw)
    return s


def test_the_speciation_sentence_and_the_attribution_come_from_the_values():
    text = cu_panel.sentence(_cu_summary(), "Fertility")
    assert text == ("The mean pH goes from 8.110 before the split date to 8.080 after (Δ -0.030), so the free copper after it "
                    "is ×1.071 the one before. At constant biological sensitivity, this change would explain at most 13% of the "
                    "30% decline of Fertility (10% with the carbonate model); the rest, a decline of 26%, is not explained by "
                    "the chemistry of copper.")
    rising_ph = cu_panel.sentence(_cu_summary(delta_pH=0.02, geochemical_share_literature_pct=-5.0), "Fertility")
    assert rising_ph.endswith("the chemistry alone would predict a rise of Fertility, not its 30% decline: the pH change explains none of it.")
    all_of_it = cu_panel.sentence(_cu_summary(geochemical_share_literature_pct=180.0, response_decline_corrected_literature_pct=-24.0),
                                  "Fertility")
    assert all_of_it.endswith("the pH change alone could explain all of the 30% decline of Fertility (it predicts 180% of it; "
                              "10% with the carbonate model).") and "-24" not in all_of_it
    assert "Fert\\*ility\\*" in cu_panel.sentence(_cu_summary(), "Fert*ility*")
    assert cu_panel.p_text(_cu_summary()) == ("One-sided Mann-Whitney, decline as measured: p < 0.001; decline left once "
                                              "corrected, Bonferroni over 2: p < 0.001 (literature factor) and p < 0.001 "
                                              "(carbonate model). Descriptive.")
    att = cu_panel.attribution(_cu_summary()).set_index("method")
    assert att.loc["literature factor", "explained by the pH (points)"] == pytest.approx(30 * 0.132)
    assert att.loc["literature factor", "not explained (points)"] == pytest.approx(30 * (1 - 0.132))
    assert att.loc["carbonate model", "p (Bonferroni over 2)"] == 2e-5
    assert cu_panel.split_text({"split_date_basis": "estimated_from_this_series"}).endswith("the p values are optimistic.")
    assert cu_panel.split_text({"split_date_basis": "external"}).startswith("The split date is external")
    assert cu_panel.split_text({"split_date_basis": None}).startswith("The study does not say how")


def test_the_alpha_of_the_study_decides_the_windows(tmp_path):
    out = _run(_write(tmp_path / "a", response=_dose_driven(-1)))
    s = json.loads((out / "thermal_legacy_summary.json").read_text())
    rows = {r["window_months"]: r for r in s["per_window"]}
    assert 0.001 < rows[12]["p_bonferroni"] < 0.05 and max(rows[24]["p_bonferroni"], rows[24]["partial_p_bonferroni"]) < 0.001
    assert s["alpha"] == 0.05 and {12, 24} <= set(s["windows_robust"])
    spec, inputs, out2 = _write(tmp_path / "b", response=_dose_driven(-1))
    d = yaml.safe_load(spec.read_text())
    d.setdefault("analysis", {})["alpha"] = 0.001
    spec.write_text(yaml.safe_dump(d, sort_keys=False))
    s2 = json.loads((_run((spec, inputs, out2)) / "thermal_legacy_summary.json").read_text())
    assert s2["alpha"] == 0.001 and 24 in s2["windows_robust"] and 12 not in s2["windows_robust"]


def test_the_panels_of_the_family_render_from_the_files_of_a_real_run(tmp_path):
    from streamlit.testing.v1 import AppTest
    out = _run(_write(tmp_path, response=_dose_driven(-1)))
    # a dose-driven response that also falls after the split date: both analyses run
    states = _states(out)
    assert states["thermal_legacy"]["status"] == "runs"
    script = (f"from pathlib import Path\nimport json\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(out)!r})\nstates = json.loads((out / 'analyses.json').read_text())['analyses']\n"
              f"panels.render_sections(out, states)\n")
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert {"Heat dose", "Chemistry"} <= set(at.radio[0].options)     # each analysis in its own section
    at.radio[0].set_value("Heat dose").run()
    assert not at.exception, [e.value for e in at.exception]
    shown = " ".join(str(m.value) for m in at.markdown)
    summary = json.loads((out / "thermal_legacy_summary.json").read_text())
    assert tl_panel.sentence(summary) in shown
    assert {"Threshold", "Both tests agree"} <= {m.label for m in at.metric}
    at.radio[0].set_value("Chemistry").run()
    assert not at.exception, [e.value for e in at.exception]
    shown = " ".join(str(m.value) for m in at.markdown)
    if states["cu_speciation"]["status"] == "runs":
        cu = json.loads((out / "cu_speciation_summary.json").read_text())
        assert cu_panel.sentence(cu, "Fertility") in shown
    else:
        assert any("Off for this study" in str(i.value) for i in at.info)


def test_both_panels_render_when_both_analyses_run(tmp_path):
    from streamlit.testing.v1 import AppTest
    out = _run(_write(tmp_path))
    states = _states(out)
    assert states["cu_speciation"]["status"] == "runs" and states["thermal_legacy"]["status"] == "runs"
    script = (f"from pathlib import Path\nimport json\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(out)!r})\nstates = json.loads((out / 'analyses.json').read_text())['analyses']\n"
              f"panels.render_sections(out, states)\n")
    at = AppTest.from_string(script, default_timeout=60).run()
    at.radio[0].set_value("Chemistry").run()
    assert not at.exception, [e.value for e in at.exception]
    shown = " ".join(str(m.value) for m in at.markdown)
    cu = json.loads((out / "cu_speciation_summary.json").read_text())
    assert cu_panel.sentence(cu, "Fertility") in shown
    labels = [m.label for m in at.metric]
    assert "Decline as measured" in labels and "Threshold" not in labels                # the chemistry alone
    at.radio[0].set_value("Heat dose").run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [m.label for m in at.metric]
    assert "Threshold" in labels and "Decline as measured" not in labels                # the heat dose alone
