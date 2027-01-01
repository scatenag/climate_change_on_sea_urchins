"""M1.9, family F3 (breaks): changepoint, regime_shift, mhw_annual_changepoint and negative_control in the engine, end to end
through `run_study.run_study` on a synthetic study of twenty years with every variable, a step in the response and in the
temperature, three control columns and a split date. Values are checked against computations written here, apart from the
module (Pettitt, the complete years, the controls' trial means, the detrending), and against the functions the pipeline of the
case uses with the same inputs (the QLR test)."""
from __future__ import annotations

import calendar
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats

from climate_change_on_sea_urchins import analyses, mhw_annual_changepoint, panels, run_study, study_frames
from climate_change_on_sea_urchins.changepoint import qlr_ar1_changepoint
from climate_change_on_sea_urchins.panels import changepoint as cp_panel, mhw_annual_changepoint as annual_panel
from climate_change_on_sea_urchins.panels import negative_control as nc_panel, regime_shift as rs_panel
from climate_change_on_sea_urchins.study_spec import StudySpecError, load_study
from test_run_study import CLOCK, _write_inputs, _write_study

FAMILY = ("changepoint", "regime_shift", "mhw_annual_changepoint", "negative_control")
START, END, SPLIT = "2001-01-01", "2020-12-31", "2011-01-01"
CONTROLS = ["c1", "c2", "c3"]
OUTLIER_LINE = 40          # the line of the response file whose second control replicate is far from the others
B = 499


def _write_long_study(folder: Path, *, adverse="decrease", controls=CONTROLS, split=SPLIT, tie_order=None, breaks=None,
                      granularity="per_trial", seed=None, alpha=None, annual_years=None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    source = {"type": "csv", "file": "response.csv", "temporal_resolution": "month", "granularity": granularity,
              "column_map": {"date": "date", "value": "value"}}
    if controls:
        source.update(control_columns=list(controls), control_label="malformed embryos", control_unit="%")
    if tie_order:
        source["tie_order"] = tie_order
    response = {"id": "r", "label": "Fertility", "nature": "index", "adverse_direction": adverse, "unit": "%", "source": source}
    if granularity == "per_trial":
        response["aggregation"] = {"period": "month", "method": "mean", "count_field": "n"}
    if split:
        response["split_date"] = split
    d = {"format_version": 2, "id": "long-study", "description": "synthetic, twenty years",
         "mhw_climatology": {"baseline_start_year": 2001, "baseline_end_year": 2010},
         "sites": [{"id": "s", "lat": 43.43, "lon": 10.40, "name": "Site", "bbox_delta": 0.1}],
         "environment": [{"catalog_id": c} for c in ("sst_daily", "salinity_monthly", "o2_monthly", "ph_monthly", "co2_monthly")],
         "responses": [response], "analysis": {"breaks": {"bootstrap": B, **(breaks or {})}}}
    if seed is not None:
        d["analysis"]["seed"] = seed
    if alpha is not None:
        d["analysis"]["alpha"] = alpha
    if annual_years is not None:
        d["analysis"]["annual"] = {"years": list(annual_years)}
    path = folder / "study.yaml"
    path.write_text(yaml.safe_dump(d, sort_keys=False))
    return path


def _write_long_inputs(folder: Path, *, seed=7, aggregated=False):
    """Daily SST with a warming step of 1.2 °C from 2012 (heatwaves after it, against the 2001-2010 climatology), four monthly
    variables, and a response that falls by a third from 2011 with one to three determinations a month (a few months missing
    before 2004 only, so the years after give a long run of consecutive months), with three control replicates."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    days = pd.date_range(START, END, freq="D")
    t = 17 + 6 * np.sin(2 * np.pi * (days.dayofyear - 110) / 365.25) + rng.normal(0, 0.4, len(days))
    t = t + np.where(days.year >= 2012, 1.2, 0.0)
    pd.DataFrame({"Datetime": days.strftime("%Y-%m-%d"), "Temperature": t}).to_csv(folder / "sst_daily.csv", index=False)
    months = pd.date_range(START, END, freq="MS")
    k = np.arange(len(months))
    season = np.sin(2 * np.pi * (months.month - 3) / 12)
    variables = {"salinity_monthly": ("Salinity", 38 + 0.2 * season + 0.002 * k + rng.normal(0, 0.05, len(k))),
                 "o2_monthly": ("O2", 230 - 10 * season - 0.05 * k + rng.normal(0, 2, len(k))),
                 "ph_monthly": ("pH", 8.1 - 0.02 * season - 0.0002 * k + rng.normal(0, 0.005, len(k))),
                 "co2_monthly": ("CO2", 380 + 8 * season + 0.3 * k + rng.normal(0, 3, len(k)))}
    partial = (months.year == 2015) & months.month.isin(range(3, 8))                    # salinity: a year of 7 months
    variables["salinity_monthly"] = ("Salinity", np.where(partial, np.nan, np.asarray(variables["salinity_monthly"][1], float)))
    for cid, (col, values) in variables.items():
        pd.DataFrame({"Datetime": months.strftime("%Y-%m-%d"), col: values}).to_csv(folder / f"{cid}.csv", index=False)
    rows = []
    level = np.where(months < pd.Timestamp(SPLIT), 30.0, 20.0)
    noise = np.zeros(len(months))
    for i in range(1, len(months)):
        noise[i] = 0.3 * noise[i - 1] + rng.normal(0, 2)
    for i, m in enumerate(months):
        if m.year < 2004 and rng.random() < 0.3:
            continue
        for _ in range(1 if aggregated else int(rng.integers(1, 4))):
            day = m + pd.Timedelta(days=int(rng.integers(0, 3)) * 10)       # some determinations share their date
            trial = rng.normal(10, 3)                                         # the control of a trial, read three times
            rows.append({"date": day.strftime("%Y-%m-%d"), "value": round(level[i] + noise[i] + rng.normal(0, 1), 3),
                         **{c: round(float(trial + rng.normal(0, 0.5)), 2) for c in CONTROLS}})
    frame = pd.DataFrame(rows)
    frame.loc[frame.sample(frac=0.15, random_state=seed).index, CONTROLS] = np.nan       # trials without a control
    frame.loc[OUTLIER_LINE - 2, CONTROLS] = [10.0, 30.0, 10.0]                           # line 40 of the file (header is line 1)
    frame.to_csv(folder / "response.csv", index=False)
    return frame


@pytest.fixture(scope="module")
def long_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("long")
    spec = _write_long_study(root / "study")
    frame = _write_long_inputs(root / "inputs")
    out = root / "out"
    assert run_study.run_study(spec, root / "inputs", out, now=CLOCK) == 0, json.loads((out / "progress.json").read_text())["error"]
    return out, frame, root


def _states(out):
    return {s["id"]: s for s in json.loads((out / "analyses.json").read_text())["analyses"]}


def _json(out, name):
    return json.loads((out / name).read_text())


# --- every analysis of the family runs, with its files and its tests -----------------------------------------------------

def test_the_four_analyses_run_in_the_command_with_the_files_of_the_registry(long_run):
    out, _, _ = long_run
    s = _states(out)
    for a in FAMILY:
        assert s[a]["status"] == "runs", (a, s[a])
        assert sorted(s[a]["files"]) == sorted(analyses.get(a).outputs), a
        assert all((out / f).is_file() for f in s[a]["files"])
        assert a in run_study.RUNNERS and analyses.get(a).in_command
    tests = json.loads((out / "run.json").read_text())["analyses_tests"]
    assert tests["changepoint"] == 2 and tests["mhw_annual_changepoint"] == 2
    assert tests["negative_control"] == 1 + 2 + 1                                   # trend, contrast (2), one trim
    table = pd.read_csv(out / "regime_shift_changepoints.csv")
    assert tests["regime_shift"] == len(table) + 2                                  # Pettitt tests and the two early-warning trends


# --- changepoint --------------------------------------------------------------------------------------------------------

def _monthly_means(frame):
    f = frame.assign(month=pd.to_datetime(frame["date"]).dt.to_period("M").dt.to_timestamp())
    return f.groupby("month")["value"].mean()


def test_the_monthly_break_is_the_qlr_of_the_monthly_means_and_finds_the_step(long_run):
    out, frame, _ = long_run
    res = _json(out, "changepoint_response.json")["monthly_series"]
    means = _monthly_means(frame)
    expected = qlr_ar1_changepoint(means.to_numpy(), B=B, seed=0)
    assert res["n"] == len(means) and res["break_index"] == expected["break_index"]
    assert res["p_value"] == pytest.approx(expected["p_value"]) and res["phi"] == pytest.approx(expected["phi"])
    assert res["break_date"] == means.index[expected["break_index"]].date().isoformat() == SPLIT
    assert res["significant"] and res["B"] == B and res["seed"] == 0
    k = expected["break_index"]
    assert res["mean_before"] == pytest.approx(means.iloc[:k].mean()) and res["mean_after"] == pytest.approx(means.iloc[k:].mean())
    assert res["toward_adverse"] is True                                            # it fell, and lower is worse
    assert res["months_without_measurement"] == 240 - len(means)


def test_the_sequence_of_determinations_is_ordered_on_date_then_line_of_the_file(long_run):
    out, frame, _ = long_run
    res = _json(out, "changepoint_response.json")["ordinal_sequence"]
    seq = frame.assign(line=frame.index + 2, d=pd.to_datetime(frame["date"])).sort_values(["d", "line"])
    expected = qlr_ar1_changepoint(seq["value"].to_numpy(), B=B, seed=0)
    assert res["n"] == len(seq) and res["break_index"] == expected["break_index"] and res["p_value"] == pytest.approx(expected["p_value"])
    assert res["values"] == pytest.approx(seq["value"].to_list()) and res["phi"] == pytest.approx(expected["phi"])   # the order itself
    assert res["n_tied"] == int(seq["d"].duplicated(keep=False).sum()) > 0
    assert res["ordering"] == "date, then line of the file"


def test_with_tie_order_none_the_sequences_with_repeated_dates_are_not_tested(tmp_path, long_run):
    _, _, root = long_run
    spec = _write_long_study(tmp_path / "study", tie_order="none")
    assert run_study.run_study(spec, root / "inputs", tmp_path / "out", now=CLOCK) == 0
    res = _json(tmp_path / "out", "changepoint_response.json")
    assert "tie_order: none" in res["ordinal_sequence"]["not_performed"] and "p_value" in res["monthly_series"]
    s = _states(tmp_path / "out")
    assert s["changepoint"]["tests"] == 1
    nc = _json(tmp_path / "out", "negative_control.json")
    assert nc["changepoints"] == [] and any("tie_order: none" in x for x in nc["not_performed"])
    assert nc["trend"]["against"].startswith("date")


def test_an_increase_as_adverse_direction_turns_the_same_fall_into_a_change_toward_better_values(tmp_path, long_run):
    _, _, root = long_run
    spec = _write_long_study(tmp_path / "study", adverse="increase")
    assert run_study.run_study(spec, root / "inputs", tmp_path / "out", now=CLOCK) == 0
    res = _json(tmp_path / "out", "changepoint_response.json")["monthly_series"]
    assert res["toward_adverse"] is False
    assert "toward better values, since a higher Fertility is worse" in cp_panel.summary(res, "Fertility", "%", "increase")


def test_an_aggregated_response_has_the_monthly_test_only(tmp_path):
    spec = _write_long_study(tmp_path / "study", granularity="aggregated", controls=None)
    _write_long_inputs(tmp_path / "inputs", aggregated=True)
    assert run_study.run_study(spec, tmp_path / "inputs", tmp_path / "out", now=CLOCK) == 0
    s = _states(tmp_path / "out")
    assert s["changepoint"]["status"] == "runs" and s["changepoint"]["tests"] == 1
    assert "one value per period" in _json(tmp_path / "out", "changepoint_response.json")["ordinal_sequence"]["not_performed"]
    assert s["negative_control"]["status"] == "not_applicable"


def test_a_response_with_too_few_months_has_the_change_point_off_with_the_count(tmp_path):
    spec = _write_study(tmp_path / "study", imputation=False)
    _write_inputs(tmp_path / "inputs")
    months = pd.date_range("2004-01-01", periods=20, freq="MS")
    pd.DataFrame({"date": months.strftime("%Y-%m-%d"), "value": np.arange(20.0)}).to_csv(tmp_path / "inputs" / "response.csv", index=False)
    assert run_study.run_study(spec, tmp_path / "inputs", tmp_path / "out", now=CLOCK) == 0
    s = _states(tmp_path / "out")["changepoint"]
    assert s["status"] == "not_applicable" and s["reasons"] == [
        "the response has 20 months with a measurement, fewer than 30; the response has 20 individual determinations, fewer than 30"]
    assert not (tmp_path / "out" / "changepoint_response.json").exists()


# --- mhw_annual_changepoint ---------------------------------------------------------------------------------------------

def _complete_years_days(out, root):
    sst = pd.read_csv(root / "inputs" / "sst_daily.csv", parse_dates=["Datetime"])
    per_year = sst.groupby(sst["Datetime"].dt.year).size()
    years = [int(y) for y, n in per_year.items() if n == (366 if calendar.isleap(int(y)) else 365)]
    ev = pd.read_csv(out / "dataset" / "mhw_annual.csv").set_index("year")["total_mhw_days"]
    return pd.Series([float(ev.get(y, 0)) for y in years], index=years)


def test_the_annual_series_is_every_complete_year_with_zero_for_a_quiet_one_and_its_break_is_the_qlr(long_run):
    out, _, root = long_run
    res = _json(out, "mhw_annual_changepoint.json")
    days = _complete_years_days(out, root)
    assert res["years"] == [2001, 2020] and res["years_left_out"] == []
    v = {x["metric"]: x for x in res["variants"]}["total_mhw_days_only"]
    assert v["years"] == list(days.index) and v["values"] == pytest.approx(list(days.values))
    assert (days == 0).any()                                                        # quiet years are in the series as 0
    expected = qlr_ar1_changepoint(days.to_numpy(), B=B, seed=0)
    assert v["break_year"] == days.index[expected["break_index"]] and v["bootstrap_p"] == pytest.approx(expected["p_value"])
    assert v["p_bonferroni"] == pytest.approx(min(1, 2 * expected["p_value"]))
    assert v["significant"] and 2011 <= v["break_year"] <= 2013


def test_the_composite_is_the_mean_of_the_z_scores_with_no_intensity_in_a_quiet_year(long_run):
    out, _, root = long_run
    v = {x["metric"]: x for x in _json(out, "mhw_annual_changepoint.json")["variants"]}["composite_zscore_4_descriptors"]
    ann = pd.read_csv(out / "dataset" / "mhw_annual.csv").set_index("year").reindex(range(2001, 2021))
    for c in ("event_count", "total_mhw_days", "cum_intensity_sum"):
        ann[c] = ann[c].fillna(0)
    ann.loc[ann["event_count"] == 0, "max_intensity"] = np.nan
    cols = ["event_count", "total_mhw_days", "max_intensity", "cum_intensity_sum"]
    z = (ann[cols] - ann[cols].mean()) / ann[cols].std(ddof=1)
    assert v["values"] == pytest.approx(z.mean(axis=1).to_list())


def _annual_at(long_run, tmp_path, alpha):
    """`mhw_annual_changepoint.run_in_study` alone, at the level `alpha`, on the dataset and the SST of the long run (the
    same series and seed, so the same p as there)."""
    out, _, root = long_run
    ds = SimpleNamespace(**{name: pd.read_csv(out / "dataset" / f"{f}.csv", **({"parse_dates": ["Datetime"]} if f in ("monthly", "mhw_monthly") else {}))
                            for name, f in (("monthly", "monthly"), ("mhw_monthly", "mhw_monthly"), ("mhw_events", "mhw_events"),
                                            ("mhw_annual", "mhw_annual"))})
    sst = pd.read_csv(root / "inputs" / "sst_daily.csv")
    spec = load_study(_write_long_study(tmp_path / "study", alpha=alpha))
    run = study_frames.StudyRun(spec=spec, frames=study_frames.frames_from_dataset(ds, sst), out=tmp_path)
    outcome = mhw_annual_changepoint.run_in_study(run)
    return _json(tmp_path, "mhw_annual_changepoint.json"), outcome


def test_the_annual_flag_is_the_bonferroni_p_over_the_two_metrics_not_the_raw_p(long_run, tmp_path):
    # PROVISIONAL (ADR-0025, methodologist 27/12): a raw p below the level whose Bonferroni p over the two metrics is not
    res, outcome = _annual_at(long_run, tmp_path, alpha=0.003)
    assert outcome.tests == 2 and res["correction"] == "Bonferroni over the 2 metrics"
    for v in res["variants"]:
        assert v["bootstrap_p"] < 0.003 <= v["p_bonferroni"] == pytest.approx(2 * v["bootstrap_p"])      # the case under test
        assert not v["significant"]
        text = annual_panel.summary(v)
        assert "no significant change of level" in text and str(v["break_year"]) not in text
        assert (f"p = {v['bootstrap_p']:.3g} with {v['B']} bootstrap draws, {v['p_bonferroni']:.3g} after Bonferroni over the two "
                "metrics, not below α = 0.003" in text)
        assert annual_panel.values_row(v)["break_year"] is None and not annual_panel.figure(v).layout.shapes
    response = _json(long_run[0], "changepoint_response.json")["monthly_series"]
    assert response["significant"] and response["p_value"] < 0.003                   # the response's break stays significant
    heat = next(v for v in res["variants"] if v["metric"] == "total_mhw_days_only")
    assert rs_panel.break_distance(response, heat) is None
    assert rs_panel.distance_sentence(response, heat, "Fertility") == (
        "No distance between the breaks is given: the change-point test finds no significant break in the heatwave days.")


def test_a_bonferroni_p_below_the_level_flags_the_break(long_run, tmp_path):
    res, _ = _annual_at(long_run, tmp_path, alpha=0.005)
    for v in res["variants"]:
        assert v["p_bonferroni"] < 0.005 and v["significant"]
        text = annual_panel.summary(v)
        assert "a change of level after" in text
        assert f"p = {v['bootstrap_p']:.3g} with {v['B']} bootstrap draws ({v['p_bonferroni']:.3g} after Bonferroni over the two metrics, below α)." in text
        assert annual_panel.values_row(v)["break_year"] == v["break_year"] and annual_panel.figure(v).layout.shapes
    heat = next(v for v in res["variants"] if v["metric"] == "total_mhw_days_only")
    assert rs_panel.break_distance(_json(long_run[0], "changepoint_response.json")["monthly_series"], heat) is not None


def test_a_short_study_has_the_annual_change_point_off_with_the_count_of_years(tmp_path):
    spec = _write_study(tmp_path / "study")
    _write_inputs(tmp_path / "inputs")
    assert run_study.run_study(spec, tmp_path / "inputs", tmp_path / "out", now=CLOCK) == 0
    s = _states(tmp_path / "out")["mhw_annual_changepoint"]
    assert s["status"] == "not_applicable" and s["reasons"] == [
        "it needs at least 15 years fully covered by the daily sea-surface temperature, and the study has 6"]
    assert not (tmp_path / "out" / "mhw_annual_changepoint.json").exists()


# --- regime_shift -------------------------------------------------------------------------------------------------------

def _pettitt(x):
    """Pettitt (1979) written out: U_t = sum_{i<=t} sum_{j>t} sign(x_j - x_i), K = max |U_t|, p ≈ 2 exp(-6K²/(n³+n²))."""
    x = np.asarray(x, float)
    n = len(x)
    u = np.array([np.sign(x[t + 1:][None, :] - x[:t + 1][:, None]).sum() for t in range(n - 1)])
    t = int(np.argmax(np.abs(u)))
    return t, min(1.0, 2 * np.exp(-6 * np.abs(u).max() ** 2 / (n ** 3 + n ** 2)))


def test_the_pettitt_breaks_match_a_written_out_pettitt_and_bh_is_over_the_table(long_run):
    out, frame, _ = long_run
    table = pd.read_csv(out / "regime_shift_changepoints.csv", dtype={"break": str})
    means = _monthly_means(frame)
    resp = table[table["kind"] == "response"].iloc[0]
    k, p = _pettitt(means.to_numpy())
    assert resp["break"] == means.index[k].date().isoformat() and resp["p_value"] == pytest.approx(p, rel=1e-9)
    assert resp["mean_before"] == pytest.approx(means.iloc[:k + 1].mean()) and resp["mean_after"] == pytest.approx(means.iloc[k + 1:].mean())
    monthly = pd.read_csv(out / "dataset" / "monthly.csv", parse_dates=["Datetime"])
    for var in ("Temperature", "Salinity", "O2", "pH", "CO2"):
        g = monthly.groupby(monthly["Datetime"].dt.year)[var]
        annual = g.mean()[g.count() == 12]
        row = table[(table["kind"] == "environment") & (table["series"] == var)].iloc[0]
        k, p = _pettitt(annual.to_numpy())
        assert row["break"] == str(annual.index[k]) and row["p_value"] == pytest.approx(p, rel=1e-9), var
        assert row["n"] == len(annual) == (19 if var == "Salinity" else 20), var        # 2015 has 7 months of salinity: left out
    years = _json(out, "regime_shift_summary.json")["annual_environment"]["Salinity"]["years"]
    assert 2015 not in years and len(years) == 19
    assert table["p_bh"].to_numpy() == pytest.approx(stats.false_discovery_control(table["p_value"].to_numpy()))
    assert set(table["series"]) >= {"heatwave days per year", "cumulative intensity per year"}
    highest = table[table["series"] == "highest intensity of the year"]
    eventful = int((pd.read_csv(out / "dataset" / "mhw_annual.csv")["event_count"] > 0).sum())
    assert len(highest) == (eventful >= 10)                                         # only the years with an event carry it
    if eventful < 10:
        notes = " ".join(_states(out)["regime_shift"]["notes"])
        assert f"break of highest intensity of the year: {eventful} years with a value" in notes


def test_the_index_is_pc1_of_the_deseasonalised_variables_rising_with_time(long_run):
    out, _, _ = long_run
    summary = _json(out, "regime_shift_summary.json")
    ix = summary["multifactorial_stress_index"]
    assert sorted(ix["variables"]) == sorted(["Temperature", "Salinity", "O2", "pH", "CO2"]) and ix["variables"][0] == "Temperature"
    monthly = pd.read_csv(out / "dataset" / "monthly.csv", parse_dates=["Datetime"]).dropna(subset=ix["variables"])
    anom = monthly[ix["variables"]] - monthly.groupby(monthly["Datetime"].dt.month)[ix["variables"]].transform("mean")
    z = (anom - anom.mean()) / anom.std()
    eig = np.linalg.eigvalsh(np.cov(z.to_numpy().T))
    assert ix["pc1_variance_explained"] == pytest.approx(eig[-1] / eig.sum())
    stress = pd.read_csv(out / "regime_shift_stress_index.csv", parse_dates=["Datetime"])
    assert len(stress) == ix["n_months"] == len(monthly)
    assert np.corrcoef(stress["stress_pc1"], np.arange(len(stress)))[0, 1] > 0
    assert ix["pc1_loadings"]["CO2"] > 0 and ix["pc1_loadings"]["O2"] < 0           # signs as they come: CO2 rises, O2 falls


def test_the_early_warning_signals_are_on_the_longest_run_with_a_window_of_half_of_it(long_run):
    out, frame, _ = long_run
    ews = _json(out, "regime_shift_summary.json")["early_warning_signals"]
    means = _monthly_means(frame)
    num = means.index.year * 12 + means.index.month
    block = np.cumsum(np.r_[True, np.diff(num) != 1])                              # a new block at every gap
    longest = pd.Series(block).value_counts().idxmax()
    run = means[block == longest]
    n, w = len(run), int(round(len(run) / 2))
    assert (ews["first"], ews["last"], ews["n"]) == (run.index[0].date().isoformat(), "2020-12-01", n) and n >= 204
    assert ews["window"] == w and len(ews["variance"]) == len(ews["dates"]) == n - w + 1
    x = run.to_numpy()
    t = np.arange(len(x))
    # R's ksmooth(kernel = "normal", bandwidth = 10% of n), as earlywarnings uses it: quartiles of the kernel at ±0.25 × bandwidth,
    # so its standard deviation is 0.25 / z(0.75) × bandwidth, and no weight beyond 4 standard deviations
    sd = 0.25 / stats.norm.ppf(0.75) * (0.1 * n)
    kernel = [np.where(np.abs(i - t) < 4 * sd, np.exp(-0.5 * ((i - t) / sd) ** 2), 0.0) for i in t]
    trend = np.array([np.sum(k * x) / np.sum(k) for k in kernel])
    resid = pd.Series(x - trend)
    assert ews["variance"] == pytest.approx(resid.rolling(w).var().dropna().to_list())
    assert ews["ar1"][0] == pytest.approx(resid.iloc[:w].autocorr(1)) and ews["ar1"][-1] == pytest.approx(resid.iloc[-w:].autocorr(1))
    assert ews["variance_kendall_tau"] == pytest.approx(stats.kendalltau(np.arange(n - w + 1), ews["variance"])[0])
    assert 0 < ews["variance_p"] <= 1 and ews["surrogates"] == 1000 and ews["seed"] == 0


def test_the_surrogate_p_is_one_sided_a_falling_variance_is_no_warning():
    from climate_change_on_sea_urchins.regime_shift import early_warning
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 1, 160)
    falling = early_warning(noise * np.linspace(3, 0.3, 160), seed=0)
    rising = early_warning(noise * np.linspace(0.3, 3, 160), seed=0)
    assert falling["variance_kendall_tau"] < -0.5 and falling["variance_p"] > 0.9            # far in the wrong tail: no warning
    assert rising["variance_kendall_tau"] > 0.5 and rising["variance_p"] < 0.05


def test_the_seed_and_the_level_of_the_study_drive_the_surrogates_the_bootstrap_and_the_verdicts(tmp_path, long_run):
    out, _, root = long_run
    spec = _write_long_study(tmp_path / "study", seed=5, alpha=0.001)        # below the smallest p of 499 draws (0.002)
    assert run_study.run_study(spec, root / "inputs", tmp_path / "out", now=CLOCK) == 0
    a = _json(out, "regime_shift_summary.json")["early_warning_signals"]
    b = _json(tmp_path / "out", "regime_shift_summary.json")["early_warning_signals"]
    assert b["seed"] == 5 and a["variance_kendall_tau"] == b["variance_kendall_tau"] and (a["variance_p"], a["ar1_p"]) != (b["variance_p"], b["ar1_p"])
    monthly = _json(tmp_path / "out", "changepoint_response.json")["monthly_series"]
    assert monthly["seed"] == 5 and monthly["alpha"] == 0.001 and not monthly["significant"]
    assert _json(out, "changepoint_response.json")["monthly_series"]["significant"]                   # at 0.05 it is
    annual = _json(tmp_path / "out", "mhw_annual_changepoint.json")["variants"]
    assert all(v["alpha"] == 0.001 and not v["significant"] for v in annual)
    nc = _json(tmp_path / "out", "negative_control.json")
    assert nc["alpha"] == 0.001 and all(cp["significant"] == (cp["p_value"] < 0.001) for cp in nc["changepoints"])
    assert nc["trend"]["min_detectable_r"] > _json(out, "negative_control.json")["trend"]["min_detectable_r"]
    assert _json(tmp_path / "out", "regime_shift_summary.json")["alpha"] == 0.001
    assert b["critical_slowing_down_detected"] == (b["variance_kendall_tau"] > 0 and b["variance_p"] < 0.001
                                                   and b["ar1_kendall_tau"] > 0 and b["ar1_p"] < 0.001)


def test_the_distance_between_breaks_comes_from_the_two_qlr_tests_and_only_when_both_are_significant(long_run):
    out, _, _ = long_run
    s = _json(out, "regime_shift_summary.json")
    assert "exposure_precedes_response_years" not in s                              # Pettitt splits give no distance (R5)
    response, heat = rs_panel.qlr_breaks(out)
    assert response == _json(out, "changepoint_response.json")["monthly_series"]
    assert heat["metric"] == "total_mhw_days_only" and response["significant"] and heat["significant"]
    d = rs_panel.break_distance(response, heat)
    assert d == int(response["break_date"][:4]) - heat["break_year"]
    assert [n for n, _ in rs_panel.headline_metrics(s, d)] == ["Years between the breaks", "Environment in one index (PC1)"]
    text = rs_panel.distance_sentence(response, heat, "Fertility")
    assert f"Heatwave days per year changed level from {heat['break_year']}, the Fertility from {response['break_date'][:7]}" in text
    # exactly one of the two significant: no distance, and the sentence says which one is not
    for r, h in (({**response, "significant": False}, heat), (response, {**heat, "significant": False})):
        assert rs_panel.break_distance(r, h) is None
    assert [n for n, _ in rs_panel.headline_metrics(s, None)] == ["Environment in one index (PC1)"]
    assert rs_panel.distance_sentence({**response, "significant": False}, heat, "Fertility").endswith("in the Fertility.")
    assert rs_panel.distance_sentence(response, {**heat, "significant": False}, "Fertility").endswith("in the heatwave days.")
    assert rs_panel.distance_sentence(None, heat, "Fertility") is None and rs_panel.break_distance(response, None) is None
    # the lines: at the start of the first year, and of the first month, of the new level; none for a break not significant
    month = pd.Timestamp(response["break_date"])
    lines = sorted(shape.x0 for shape in rs_panel.exposure_figure(s, response, heat).layout.shapes)
    assert lines == pytest.approx(sorted([heat["break_year"] - 0.5, month.year - 0.5 + (month.month - 1) / 12]))
    assert len(rs_panel.exposure_figure(s, response, {**heat, "significant": False}).layout.shapes) == 1
    assert not rs_panel.exposure_figure(s, None, None).layout.shapes


def test_the_order_of_the_breaks_is_said_with_the_one_that_came_first():
    r = {"significant": True, "break_date": "2014-03-01"}
    assert "the heatwave break comes first, 2 yr before" in rs_panel.distance_sentence(r, {"significant": True, "break_year": 2012}, "F")
    assert "the break of the F comes first, 1 yr before" in rs_panel.distance_sentence(r, {"significant": True, "break_year": 2015}, "F")
    assert "both fall in the same year" in rs_panel.distance_sentence(r, {"significant": True, "break_year": 2014}, "F")
    assert rs_panel.headline_metrics({"response_label": "F", "multifactorial_stress_index": None}, -1) == [("Years between the breaks", "1 (F first)")]


def test_a_short_study_has_the_parts_of_regime_shift_it_cannot_carry_listed_with_their_counts(tmp_path):
    spec = _write_study(tmp_path / "study", imputation=False)
    _write_inputs(tmp_path / "inputs", missing=0.0)
    assert run_study.run_study(spec, tmp_path / "inputs", tmp_path / "out", now=CLOCK) == 0
    s = _states(tmp_path / "out")["regime_shift"]
    assert s["status"] == "runs"
    notes = " ".join(s["notes"])
    assert "6 complete years, fewer than 10" in notes and "environmental index: 1 variable(s), it needs at least 2" in notes
    assert "Temperature: 6 years with all 12 months, fewer than 10" in notes
    assert "Fertility" not in notes                                                 # nothing the study wrote


# --- negative_control ---------------------------------------------------------------------------------------------------

def _trials(frame, columns=CONTROLS):
    f = frame.assign(line=frame.index + 2, d=pd.to_datetime(frame["date"]), m=frame[columns].mean(axis=1))
    return f.dropna(subset=["m"]).sort_values(["d", "line"]).reset_index(drop=True)


def test_the_controls_are_the_mean_of_the_replicates_in_file_order_with_trend_contrast_and_qlr(long_run):
    out, frame, _ = long_run
    res = _json(out, "negative_control.json")
    tr = _trials(frame)
    assert res["n_with_control"] == len(tr) and res["n_determinations"] == len(frame)
    assert res["series"]["mean"] == pytest.approx(tr["m"].to_list()) and res["series"]["line"] == tr["line"].to_list()
    rho, p = stats.spearmanr(np.arange(len(tr)), tr["m"])
    assert res["trend"]["spearman_rho"] == pytest.approx(rho) and res["trend"]["spearman_p"] == pytest.approx(p)
    pre, post = tr.loc[tr["d"] < SPLIT, "m"], tr.loc[tr["d"] >= SPLIT, "m"]
    assert res["contrast"]["mannwhitney_p"] == pytest.approx(stats.mannwhitneyu(pre, post).pvalue)
    assert res["contrast"]["levene_p"]["median"] == pytest.approx(stats.levene(pre, post).pvalue)
    [cp] = res["changepoints"]
    expected = qlr_ar1_changepoint(tr["m"].to_numpy(), trim=0.15, B=B, seed=0)
    assert cp["trim"] == 0.15 and cp["break_index"] == expected["break_index"] and cp["p_value"] == pytest.approx(expected["p_value"])
    assert res["control_label"] == "malformed embryos" and res["control_unit"] == "%"


def test_the_replicate_far_from_the_others_is_flagged_by_its_line(long_run):
    out, _, _ = long_run
    flags = _json(out, "negative_control.json")["replicate_outliers"]["flags"]
    assert {f["line"] for f in flags} == {OUTLIER_LINE}                            # only the trial with the planted reading
    worst = max(flags, key=lambda f: f["deviation_from_other_two"])
    assert worst["flagged_replicate"] == "c2" and worst["replicate_values"] == [10.0, 30.0, 10.0]


def test_the_trims_and_the_annual_years_declared_in_the_study_are_honoured(tmp_path, long_run):
    out, _, root = long_run
    spec = _write_long_study(tmp_path / "study", breaks={"negative_control_qlr_trims": [0.1, 0.2]}, annual_years=(2003, 2018))
    assert run_study.run_study(spec, root / "inputs", tmp_path / "out", now=CLOCK) == 0
    res = _json(tmp_path / "out", "negative_control.json")
    assert [c["trim"] for c in res["changepoints"]] == [0.1, 0.2]
    assert _states(tmp_path / "out")["negative_control"]["tests"] == 1 + 2 + 2
    annual = _json(tmp_path / "out", "mhw_annual_changepoint.json")
    assert annual["years"] == [2003, 2018] and annual["declared_years"] == [2003, 2018]
    days = {x["metric"]: x for x in annual["variants"]}["total_mhw_days_only"]
    full = {x["metric"]: x for x in _json(out, "mhw_annual_changepoint.json")["variants"]}["total_mhw_days_only"]
    assert days["years"] == list(range(2003, 2019)) and days["values"] == full["values"][2:18]
    assert "within the years the study declares (2003–2018)" in annual_panel.years_caption(annual)
    assert _json(out, "mhw_annual_changepoint.json")["declared_years"] is None


def test_without_a_split_date_only_trend_and_qlr_and_with_fewer_than_three_columns_no_replicate_check(tmp_path, long_run):
    _, frame, root = long_run
    spec = _write_long_study(tmp_path / "study", split=None, controls=["c1", "c3"])
    assert run_study.run_study(spec, root / "inputs", tmp_path / "out", now=CLOCK) == 0
    res = _json(tmp_path / "out", "negative_control.json")
    assert res["contrast"] is None and res["replicate_outliers"] is None
    assert "before/after contrast: the study declares no split date" in res["not_performed"]
    assert any(x.startswith("replicate check: 2 control column(s)") for x in res["not_performed"])
    assert _states(tmp_path / "out")["negative_control"]["tests"] == 2
    assert res["series"]["mean"] == pytest.approx(_trials(frame, ["c1", "c3"])["m"].to_list())


def test_too_few_controls_turn_the_analysis_off_with_the_count(tmp_path):
    spec = _write_study(tmp_path / "study")
    _write_inputs(tmp_path / "inputs")
    study = yaml.safe_load(spec.read_text())
    study["responses"][0]["source"]["control_columns"] = ["c1"]
    spec.write_text(yaml.safe_dump(study))
    r = pd.read_csv(tmp_path / "inputs" / "response.csv")
    r["c1"] = np.where(np.arange(len(r)) < 12, 5.0, np.nan)
    r.to_csv(tmp_path / "inputs" / "response.csv", index=False)
    assert run_study.run_study(spec, tmp_path / "inputs", tmp_path / "out", now=CLOCK) == 0
    s = _states(tmp_path / "out")["negative_control"]
    assert s["status"] == "not_applicable" and s["reasons"] == [
        "it needs at least 20 determinations with a negative control, and the study has 12"]
    assert not (tmp_path / "out" / "negative_control.json").exists()


def _controls_only(tmp_path, controls: dict, *, basis=None):
    """negative_control.run_in_study on its own, with forty monthly determinations from 2009-05 (twenty on each side of the
    split date) and the given control columns: it reads the study, the observations and nothing else."""
    from climate_change_on_sea_urchins import negative_control
    from climate_change_on_sea_urchins.study_frames import StudyRun
    path = _write_long_study(tmp_path / "study", controls=list(controls))
    if basis:
        d = yaml.safe_load(path.read_text())
        d["responses"][0]["split_date_basis"] = basis
        path.write_text(yaml.safe_dump(d, sort_keys=False))
    n = len(next(iter(controls.values())))
    obs = pd.DataFrame({"Datetime": pd.date_range("2009-05-01", periods=n, freq="MS"), "line": np.arange(n) + 2,
                        "value": 1.0, **controls})
    outcome = negative_control.run_in_study(StudyRun(spec=load_study(path), frames=None, out=tmp_path, observations=obs))
    return outcome, _json(tmp_path, "negative_control.json")


def test_a_control_with_the_same_value_everywhere_has_no_computable_trend_and_no_verdict(tmp_path):
    _, res = _controls_only(tmp_path, {c: [5.0] * 40 for c in CONTROLS})
    assert res["constant"] and res["trend"]["spearman_p"] is None and res["trend"]["spearman_rho"] is None
    assert res["contrast"]["levene_p"]["median"] is None and res["contrast"]["mannwhitney_p"] == 1.0
    assert res["changepoints"] == [] and "change point: the control has the same value in all 40 determinations" in res["not_performed"]
    assert "NaN" not in (tmp_path / "negative_control.json").read_text()               # strict JSON: null, never NaN
    text = nc_panel.summary(res)
    assert "It has the same value, 5 %, in every one of them." in text
    assert "could not be computed" in text and "the control moved" not in text and "No change detected" not in text


def test_the_contrast_says_how_the_split_date_was_chosen(tmp_path):
    rng = np.random.default_rng(3)
    controls = {c: list(rng.normal(10, 2, 40)) for c in CONTROLS}
    for basis, words in (("estimated_from_this_series", "a p value at that date is optimistic"),
                         ("external", "external to these data"), (None, "does not say how the split date was chosen")):
        _, res = _controls_only(tmp_path / str(basis), controls, basis=basis)
        assert res["contrast"]["split_date_basis"] == basis and words in res["contrast"]["basis_text"]
        assert words in nc_panel.summary(res)


def test_a_trial_with_one_replicate_missing_keeps_the_mean_of_the_others(tmp_path):
    rng = np.random.default_rng(4)
    controls = {c: list(rng.normal(10, 2, 40)) for c in CONTROLS}
    controls["c3"][5] = np.nan                                                          # one reading of one trial, not the row
    _, res = _controls_only(tmp_path, controls)
    assert res["n_with_control"] == 40
    assert res["series"]["mean"][5] == pytest.approx((controls["c1"][5] + controls["c2"][5]) / 2)
    assert res["replicate_outliers"]["n_checked"] == 39 and res["series"]["replicates"]["c3"][5] is None


# --- the study fields ---------------------------------------------------------------------------------------------------

def test_the_fields_of_the_family_have_documented_defaults_and_are_validated(tmp_path):
    spec = load_study(_write_study(tmp_path / "a"))
    assert spec.analysis.breaks.bootstrap == 999 and spec.analysis.breaks.negative_control_qlr_trims == [0.15]
    assert spec.responses[0].source.tie_order == "file_order" and spec.responses[0].source.control_label is None
    for i, bad in enumerate(({"bootstrap": 100}, {"negative_control_qlr_trims": [0.4]}, {"negative_control_qlr_trims": [0.1, 0.1]},
                             {"trims": [0.1]})):
        with pytest.raises(StudySpecError):
            load_study(_write_long_study(tmp_path / f"b{i}", breaks=bad))
    with pytest.raises(StudySpecError):
        load_study(_write_long_study(tmp_path / "c", tie_order="random"))


# --- the sentences come from the values ---------------------------------------------------------------------------------

PART = {"significant": True, "last_before_date": "2010-12-01", "break_date": "2011-01-01", "ci90_lo_date": "2010-06-01",
        "ci90_hi_date": "2011-05-01", "p_value": 0.002, "B": 999, "alpha": 0.05, "mean_before": 30.0, "mean_after": 20.0,
        "toward_adverse": True, "n": 200}


def test_the_change_point_sentence_comes_from_the_values_and_hides_a_non_significant_split():
    text = cp_panel.summary(PART, "Fertility", "%", "decrease")
    assert text == ("The Fertility changed level between 2010-12-01 and 2011-01-01 (90% interval of the position: 2010-06-01 to "
                    "2011-05-01), p = 0.002 with 999 bootstrap draws. Mean before 30 %, after 20 %: a change toward worse values, "
                    "since a lower Fertility is worse.")
    quiet = cp_panel.summary({**PART, "significant": False, "p_value": 0.4}, "Fertility", "%", "decrease")
    assert quiet.startswith("No significant change of level in the Fertility: p = 0.4") and "2011" not in quiet
    assert cp_panel.ordinal_note({"n_tied": 7, "n": 50}).startswith("7 of the 50 determinations share their date")
    assert cp_panel._unit("1") == "" and cp_panel._unit("%") == " %"


def test_the_annual_sentence_names_the_last_year_before_the_break_in_the_series():
    # 2011 is not a complete year: the last year before the new level is 2010, not the calendar year before 2012
    v = {"metric": "total_mhw_days_only", "significant": True, "break_year": 2012, "years": [2008, 2009, 2010, 2012, 2013, 2014],
         "ci90_lo_year": 2010, "ci90_hi_year": 2013, "bootstrap_p": 0.01, "B": 999, "p_bonferroni": 0.02, "alpha": 0.05}
    assert annual_panel.summary(v).startswith("Heatwave days per year: a change of level after 2010, first year of the new level 2012 "
                                              "(90% interval 2010–2013); p = 0.01")
    quiet = annual_panel.summary({**v, "significant": False, "bootstrap_p": 0.3})
    assert "no significant change" in quiet and "2012" not in quiet


def test_the_values_tables_leave_the_place_of_a_break_that_is_not_significant_empty():
    part = {**PART, "phi": 0.2, "F_max": 9.0, "seed": 0, "trim": 0.15}
    assert cp_panel.values_row("monthly", part)["break_date"] == "2011-01-01"
    quiet = cp_panel.values_row("monthly", {**part, "significant": False})
    assert [quiet[k] for k in ("break_date", "ci90_lo_date", "ci90_hi_date")] == [None] * 3 and quiet["p_value"] == 0.002
    v = {"metric": "total_mhw_days_only", "year_range": "2001-2020", "n": 20, "phi": 0.1, "F_max": 8.0, "break_year": 2012,
         "ci90_lo_year": 2010, "ci90_hi_year": 2013, "bootstrap_p": 0.3, "p_bonferroni": 0.6, "B": 999, "seed": 0, "trim": 0.15,
         "significant": False}
    assert [annual_panel.values_row(v)[k] for k in ("break_year", "ci90_lo_year", "ci90_hi_year")] == [None] * 3
    assert annual_panel.values_row({**v, "significant": True})["break_year"] == 2012


def test_the_annual_caption_says_the_years_left_out():
    assert "Left out" not in annual_panel.years_caption({"years": [2001, 2020], "year_start_month": 1, "years_left_out": []})
    text = annual_panel.years_caption({"years": [2001, 2020], "year_start_month": 1, "years_left_out": [2007, 2011]})
    assert "every year from 2001 to 2020" in text and "Left out, because the temperature does not cover them in full: 2007, 2011 (2 years)." in text


def test_the_control_sentence_says_stable_only_with_every_p_above_the_level_and_with_the_detectable_size():
    res = {"alpha": 0.05, "control_unit": "%", "control_label": "malformed embryos", "n_determinations": 100, "n_with_control": 80,
           "trend": {"against": "order of the determinations", "spearman_rho": 0.05, "spearman_p": 0.6, "n": 80, "min_detectable_r": 0.31},
           "contrast": {"split_date": "2011-01-01", "mean_pre": 10.0, "mean_post": 10.4, "mannwhitney_p": 0.5,
                        "levene_p": {"median": 0.7, "mean": 0.6, "trimmed": 0.65}, "n_pre": 40, "n_post": 40,
                        "basis_text": "the study does not say how the split date was chosen"},
           "changepoints": [{"trim": 0.15, "significant": False, "p_value": 0.3, "break_date": "2015-01-01", "phi": 0.1, "B": 999}]}
    text = nc_panel.summary(res)
    assert text.startswith("80 of 100 determinations have the malformed embryos. Trend along the order of the determinations: ρ = +0.05")
    assert "mean 10 % → 10.4 %" in text and "No change detected at 0.05" in text and "|ρ| ≥ 0.31" in text
    assert "Levene p = 0.7); the study does not say how the split date was chosen." in text
    moved = nc_panel.summary({**res, "changepoints": [{**res["changepoints"][0], "significant": True, "p_value": 0.01,
                                                       "mean_pre": 10.0, "mean_post": 14.0}]})
    assert "No change detected" not in moved and "the control moved" in moved and "from 2015-01-01" in moved
    contrast_only = nc_panel.summary({**res, "contrast": {**res["contrast"], "mannwhitney_p": 0.01}})
    assert "No change detected" not in contrast_only
    table = nc_panel.tests_table(res)
    assert len(table) == 4 and "2015" not in table["value"].iloc[-1]                 # a split that is not significant has no place
    assert "from 2015-01-01" in nc_panel.tests_table({**res, "changepoints": [{**res["changepoints"][0], "significant": True}]})["value"].iloc[-1]
    # a test that cannot be computed is said, and is neither a change nor a sign of stability
    blind = {**res, "trend": {**res["trend"], "spearman_rho": None, "spearman_p": None},
             "contrast": {**res["contrast"], "levene_p": {"median": None, "mean": None, "trimmed": None}}}
    text = nc_panel.summary(blind)
    assert "ρ = not computable (p = not computable)" in text and "Levene p = not computable" in text
    assert "the control moved" not in text and "No change detected" not in text
    assert "the trend, the spread before / after could not be computed" in text
    assert nc_panel.tests_table(blind)["p"].isna().sum() == 2


def test_the_breaks_sentence_describes_the_split_of_each_variable_and_calls_none_significant():
    t = pd.DataFrame({"series": ["A", "B", "C"], "break": ["2010-05-01", "2012", "2001"], "p_value": [0.001, 0.04, 0.5],
                      "p_bh": [0.003, 0.06, 0.5], "kind": ["response", "environment", "environment"]})
    text = rs_panel.breaks_sentence(t)
    assert text.startswith("Largest rank split of each variable: B after 2012 (p = 0.04), C after 2001 (p = 0.5). Descriptive")
    assert "significant" not in text and "A after" not in text
    assert rs_panel.breaks_sentence(t[t["kind"] == "response"]) == "No variable could be split."


def test_the_verdict_comes_from_the_values_and_calls_no_pettitt_split_significant(long_run):
    from climate_change_on_sea_urchins.regime_shift import _verdict
    out, _, _ = long_run
    s = _json(out, "regime_shift_summary.json")
    r, h = s["response_regime_shift"], s["mhw_exposure_break"]
    text = _verdict("Fertility", r, h, s["multifactorial_stress_index"], s["early_warning_signals"], 0.05)
    assert f"Largest rank split of the Fertility: after {r['break'][:7]}" in text and f"Pettitt p = {r['p_value']:.2g}" in text
    assert "its p is too small" in text and " significant" not in text.split("Early-warning")[0]
    assert s["verdict"] == text and s["pettitt"].startswith("descriptive")
    quiet = _verdict("Fertility", r, None, None, None, 0.05)
    assert "heatwave" not in quiet and "PC1" not in quiet and "Early-warning" not in quiet


# --- the panels from the files of a real run ----------------------------------------------------------------------------

def test_the_panels_render_from_the_files_of_a_real_run(long_run):
    from streamlit.testing.v1 import AppTest
    out, _, _ = long_run
    script = (f"from pathlib import Path\nimport json\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(out)!r})\nstates = json.loads((out / 'analyses.json').read_text())['analyses']\n"
              f"panels.render_sections(out, states)\n")
    at = AppTest.from_string(script, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    for section in ("Regime shift", "Marine heatwaves", "Before / after"):
        assert section in at.radio[0].options
        at.radio[0].set_value(section).run()
        assert not at.exception, (section, [e.value for e in at.exception])
        shown = " ".join(str(m.value) for m in at.markdown)
        if section == "Regime shift":
            assert _json(out, "regime_shift_summary.json")["verdict"] in shown
            res = _json(out, "changepoint_response.json")["monthly_series"]
            assert cp_panel.summary(res, "Fertility", "%", "decrease") in shown
            assert "Years between the breaks" in [m.label for m in at.metric]
            assert "Break in heatwave days" not in [m.label for m in at.metric]           # no Pettitt split is a metric
            assert rs_panel.distance_sentence(*rs_panel.qlr_breaks(out), "Fertility") in shown
        if section == "Before / after":
            assert nc_panel.summary(_json(out, "negative_control.json")) in shown
        if section == "Marine heatwaves":
            for v in _json(out, "mhw_annual_changepoint.json")["variants"]:
                assert annual_panel.summary(v) in shown
    for a in FAMILY:
        assert panels.panel(a).SECTION in panels.SECTIONS


def test_no_word_of_the_case_in_the_panels():
    root = Path(panels.__file__).parent
    for a in FAMILY:
        text = (root / f"{a}.py").read_text()
        for word in ("EC50", "Livorno", "urchin", "µg/L", "2016", "copper"):
            assert word not in text, (a, word)


def test_the_convention_of_the_pettitt_means_is_declared_in_the_summary(long_run):
    # ADR-0025, N3 of 31/12: the break is x_t, the last value before the change (Pettitt 1979 splits x_1..x_t from x_t+1..x_T);
    # the mean before includes it. Said in the output, not only in the code.
    from climate_change_on_sea_urchins import regime_shift
    out, _, _ = long_run
    s = _json(out, "regime_shift_summary.json")
    assert s["pettitt_means"] == regime_shift.PETTITT_MEANS
    assert "up to and including the break" in s["pettitt_means"] and "after it" in s["pettitt_means"]


def test_a_constant_series_has_no_pettitt_split():
    # every |U_t| is 0 on a constant series: argmax would put a "break" at the first value with p = 1
    from climate_change_on_sea_urchins import regime_shift
    assert regime_shift._pettitt_row("environment", "pH", list(range(12)), [8.1] * 12) is None
    assert regime_shift._pettitt_row("environment", "pH", list(range(12)), [8.1] * 11 + [8.0]) is not None
