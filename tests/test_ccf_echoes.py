"""The echo marks on the first-difference correlation (ADR-0025, F1, PROVISIONAL, 26/12) and the study's α in step 3.

A first difference spreads one real lag onto its neighbours with the opposite sign. A lag that passes the correction but adds
nothing once a stronger lag is known (its partial Spearman, given the lags kept before it, has p >= α) is marked "probable echo"
of the nearest kept lag. The mark is a reading aid: it changes no p, no corrected p, no count. It is computed in the engine only
(`ccf.csv` of ccsu-run-study and the engine's `ccf_results_diff.csv`), never for Livorno's pipeline.

The partial correlations are checked against the closed formula of the first-order partial correlation on ranks, not against the
module; the demo case is the one of the app (synthetic environment, seed demo.DEMO_SEED; test series seed 1, lag 3)."""
from __future__ import annotations

import datetime as dt
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats
from statsmodels.stats.multitest import multipletests

from climate_change_on_sea_urchins import demo, download, known_truth, mhw_analysis, run_study, step_run
from climate_change_on_sea_urchins.panels import mhw_analysis as lag_panel

CLOCK = lambda: dt.datetime(2026, 12, 27, 9, 0, tzinfo=dt.timezone.utc)
ECHO_COLUMNS = ["echo_of", "partial_r", "partial_p", "partial_n"]


def _demo_study(base: Path, *, alpha: float | None = None) -> Path:
    """The demo's synthetic environment and the test series of step 2 with the app's defaults (seed 1, lag 3, share 0.5)."""
    inputs = base / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    for result in demo.environment(demo.DEMO_SEED).values():
        download.write_result(result, inputs)
    folder = base / "study"
    known_truth.make_study(inputs / "sst_daily.csv", folder, seed=1, lat=demo.SITE["lat"], lon=demo.SITE["lon"],
                           baseline=demo.BASELINE, lag=3, signal_share=0.5, variables=demo.MONTHLY_IDS)
    if alpha is not None:
        spec = yaml.safe_load((folder / "study.yaml").read_text())
        spec["analysis"] = {"alpha": alpha}
        (folder / "study.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    return folder


def _run(folder: Path, out: Path, monkeypatch, runners=("mhw_analysis",)) -> Path:
    for name in [n for n in run_study.RUNNERS if n not in runners]:
        monkeypatch.delitem(run_study.RUNNERS, name)
    assert run_study.run_study(folder / "study.yaml", folder, out, now=CLOCK) == 0, (out / "progress.json").read_text()
    return out


@pytest.fixture(scope="module")
def demo_folder(tmp_path_factory):
    return _demo_study(tmp_path_factory.mktemp("echo_demo"))


@pytest.fixture
def demo_out(demo_folder, tmp_path, monkeypatch):
    return _run(demo_folder, tmp_path / "out", monkeypatch)


def _first_order_partial(y, x, z):
    """The partial correlation of x and y given z, from the three rank correlations (closed formula), on the rows with all three."""
    m = np.isfinite(y) & np.isfinite(x) & np.isfinite(z)
    ry, rx, rz = (stats.rankdata(v[m]) for v in (y, x, z))
    rxy, rxz, ryz = np.corrcoef(rx, ry)[0, 1], np.corrcoef(rx, rz)[0, 1], np.corrcoef(ry, rz)[0, 1]
    r = (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    n = int(m.sum())
    t = r * np.sqrt((n - 3) / (1 - r ** 2))
    return r, 2 * stats.t.sf(abs(t), n - 3), n


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    return x if k == 0 else np.r_[np.full(k, np.nan), x[:-k]]


def _demo_frame(out: Path):
    monthly = pd.read_csv(out / "dataset" / "monthly.csv", parse_dates=["Datetime"])
    mhw = pd.read_csv(out / "dataset" / "mhw_monthly.csv", parse_dates=["Datetime"])
    anomaly = monthly[["Datetime"]].merge(mhw[["Datetime", "anomaly_mean"]], on="Datetime", how="left")["anomaly_mean"]
    dy = run_study.consecutive_real_difference(monthly, "response", "response_imputed")
    return anomaly.diff().to_numpy(), dy


# --- the rule on the demo: one true lag, three echoes ----------------------------------------------------------------------

def test_in_the_demo_lags_2_4_and_5_are_probable_echoes_of_the_true_lag_3(demo_out):
    ccf = pd.read_csv(demo_out / "ccf.csv").set_index("lag")
    assert list(ccf.columns[-4:]) == ECHO_COLUMNS
    passing = sorted(ccf.index[ccf["p_bh"] < 0.05])
    assert passing == [2, 3, 4, 5]                                   # the result the demo always showed
    assert pd.isna(ccf.loc[3, "echo_of"])                            # the strongest is kept, with nothing to condition on
    assert ccf.loc[[2, 4, 5], "echo_of"].tolist() == [3, 3, 3]
    assert (ccf.loc[[2, 4, 5], "partial_p"] >= 0.05).all()
    others = [k for k in ccf.index if k not in (2, 4, 5)]
    assert ccf.loc[others, "echo_of"].isna().all()
    assert ccf.loc[[k for k in others if k != 3], ["partial_r", "partial_p", "partial_n"]].isna().all().all()


def test_the_partial_values_are_the_partial_spearman_given_the_kept_lag(demo_out):
    ccf = pd.read_csv(demo_out / "ccf.csv").set_index("lag")
    dx, dy = _demo_frame(demo_out)
    for j in (2, 4, 5):                                              # each conditioned on lag 3 alone, the only one kept
        r, p, n = _first_order_partial(dy, _shift(dx, j), _shift(dx, 3))
        assert ccf.loc[j, "partial_r"] == pytest.approx(r, abs=1e-10)
        assert ccf.loc[j, "partial_p"] == pytest.approx(p, rel=1e-8)
        assert ccf.loc[j, "partial_n"] == n


def test_two_true_lags_far_apart_are_both_kept_and_each_echo_goes_to_the_nearest(demo_out):
    """A response with two true lags, 3 and 8 (seed 0 of a fixed generator on the demo's anomaly): both are kept; 4 is an echo of
    3 and 7 of 8, the kept lag nearest to each."""
    dx, _ = _demo_frame(demo_out)
    anomaly = pd.Series(np.r_[0.0, np.nancumsum(dx[1:])])
    z = lambda v: (v - np.nanmean(v)) / np.nanstd(v)
    rng = np.random.default_rng(0)
    signal = -z(anomaly.shift(3).to_numpy()) - 0.8 * z(anomaly.shift(8).to_numpy())
    y = z(signal) * np.sqrt(0.5) + rng.normal(0, np.sqrt(0.5), len(anomaly))
    y[rng.random(len(anomaly)) < 0.3] = np.nan
    real = np.isfinite(y)
    dy = np.where(real & np.r_[False, real[:-1]], np.r_[np.nan, np.diff(y)], np.nan)
    frame = pd.DataFrame({"driver": dx, "target": dy})
    table = mhw_analysis.ccf_at_lags(frame, "driver", ["target"], 12)
    table["p_bh"] = multipletests(table["p_value"], method="fdr_bh")[1]
    marks = mhw_analysis.echo_marks(frame, "driver", "target", table, 0.05)
    got = pd.concat([table, marks], axis=1).set_index("lag")
    assert sorted(got.index[got["p_bh"] < 0.05]) == [3, 4, 7, 8]
    assert got.loc[[3, 8], "echo_of"].isna().all()                  # both true lags kept
    assert got.loc[8, "partial_p"] < 0.05
    assert got.loc[4, "echo_of"] == 3 and got.loc[7, "echo_of"] == 8


def test_the_order_is_by_decreasing_r_and_a_tie_goes_to_the_smaller_lag():
    """Lag 2 and lag 4 are the same series (|r| tied): the smaller lag is kept first, the other is its echo (it adds nothing)."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=300)
    frame = pd.DataFrame({"d": x})
    frame["t"] = np.r_[np.full(2, np.nan), x[:-2]] + 0.5 * rng.normal(size=300)
    table = pd.DataFrame({"variable": "t", "lag": [2, 4], "spearman_r": [0.5, -0.5], "p_value": [1e-6, 1e-6], "n": [298, 296],
                          "p_bh": [1e-6, 1e-6]})
    marks = mhw_analysis.echo_marks(frame, "d", "t", table, 0.05)
    assert pd.isna(marks["echo_of"].iloc[0]) and marks["echo_of"].iloc[1] == 2


# --- the marks change nothing else ---------------------------------------------------------------------------------------

def _no_marks(frame, driver, target, table, alpha):
    return pd.DataFrame({"echo_of": pd.array([pd.NA] * len(table), dtype="Int64"), "partial_r": np.nan, "partial_p": np.nan,
                         "partial_n": pd.array([pd.NA] * len(table), dtype="Int64")}, index=table.index)


def test_the_marks_change_no_p_no_corrected_p_and_no_count(demo_folder, tmp_path, monkeypatch):
    marked = _run(demo_folder, tmp_path / "marked", monkeypatch)
    with monkeypatch.context() as m:
        m.setattr(mhw_analysis, "echo_marks", _no_marks)
        plain = _run(demo_folder, tmp_path / "plain", monkeypatch)
    for name in ("ccf.csv", "ccf_results_diff.csv"):
        a, b = pd.read_csv(marked / name), pd.read_csv(plain / name)
        assert a["echo_of"].notna().any() or name != "ccf.csv"
        keep = [c for c in a.columns if c not in ECHO_COLUMNS]
        assert a[keep].to_csv(index=False) == b[keep].to_csv(index=False), name          # byte for byte
    ra, rb = (json.loads((d / "run.json").read_text()) for d in (marked, plain))
    assert ra["tests"] == rb["tests"] and ra["analyses_tests"] == rb["analyses_tests"]
    sa, sb = (json.loads((d / "mhw_analysis_summary.json").read_text()) for d in (marked, plain))
    assert sa["tests"] == sb["tests"] and sa["ccf_diff"] == sb["ccf_diff"]
    assert (marked / "analyses.json").read_text() == (plain / "analyses.json").read_text()


def test_livorno_never_gets_the_marks():
    """The pipeline of the case writes ccf_results_diff.csv through `run`, `compute_ccf` and `ccf_at_lags`; none of them, nor the
    engine's `_lag_table`, computes a mark (the golden master holds the file itself)."""
    for fn in (mhw_analysis.run, mhw_analysis.compute_ccf, mhw_analysis.ccf_at_lags, mhw_analysis._lag_table):
        assert "echo_marks" not in inspect.getsource(fn), fn.__name__
    callers = [n for n, f in inspect.getmembers(mhw_analysis, inspect.isfunction)
               if f.__module__ == mhw_analysis.__name__ and "echo_marks(" in inspect.getsource(f) and n != "echo_marks"]
    assert callers == ["run_in_study"]


# --- the engine's table: marks within each variable ------------------------------------------------------------------------

def test_the_engine_table_marks_each_variable_on_its_own_correction(demo_out):
    diff = pd.read_csv(demo_out / "ccf_results_diff.csv")
    assert list(diff.columns[-4:]) == ECHO_COLUMNS
    monthly = pd.read_csv(demo_out / "dataset" / "monthly.csv", parse_dates=["Datetime"])
    mhw = pd.read_csv(demo_out / "dataset" / "mhw_monthly.csv", parse_dates=["Datetime"])
    g = monthly.merge(mhw, on="Datetime", how="left")
    frame = pd.DataFrame({c: g[c].diff() for c in ["mhw_peak_intensity", *[v for v in diff["variable"].unique() if v != "response"]]})
    frame["response"] = run_study.consecutive_real_difference(g, "response", "response_imputed")
    for v, rows in diff.groupby("variable", sort=False):
        expected = mhw_analysis.echo_marks(frame, "mhw_peak_intensity", v, rows.drop(columns=ECHO_COLUMNS), 0.05)
        assert rows["echo_of"].astype("Int64").tolist() == expected["echo_of"].tolist(), v
        assert np.allclose(rows["partial_p"], expected["partial_p"], equal_nan=True), v
        marked = rows[rows["echo_of"].notna()]
        assert (marked["p_bh"] < 0.05).all()                          # a mark only on a lag that passes within its variable
    summary = json.loads((demo_out / "mhw_analysis_summary.json").read_text())
    assert summary["echo_rule"] == mhw_analysis.ECHO_RULE
    assert summary["driver_diff_acf1"] == pytest.approx(_acf1(frame["mhw_peak_intensity"].to_numpy()), abs=1e-12)


# --- the parameters of the run -------------------------------------------------------------------------------------------

def _acf1(x: np.ndarray) -> float:
    """The lag-1 autocorrelation (the usual estimator: one mean, one variance) over the consecutive pairs both present."""
    ok = np.isfinite(x)
    c = x - x[ok].mean()
    both = ok[1:] & ok[:-1]
    return float((c[1:][both] * c[:-1][both]).sum() / both.sum() / (c[ok] ** 2).mean())


def test_run_json_carries_alpha_the_rule_and_the_autocorrelation_of_the_driver_changes(demo_out):
    p = json.loads((demo_out / "run.json").read_text())["parameters"]
    assert p["alpha"] == 0.05 and p["echo_rule"] == mhw_analysis.ECHO_RULE and "not a test" in p["echo_rule"]
    dx, _ = _demo_frame(demo_out)
    assert p["driver_diff_acf1"] == pytest.approx(_acf1(dx), abs=1e-12)
    assert p["driver_diff_acf1"] < -0.3                               # the demo's anomaly changes: negatively autocorrelated


# --- what step 3 says ----------------------------------------------------------------------------------------------------

def test_the_result_box_lists_the_kept_lag_and_names_the_echoes(demo_out):
    ccf = pd.read_csv(demo_out / "ccf.csv")
    run = json.loads((demo_out / "run.json").read_text())
    text = step_run.describe_result(ccf, run)
    assert "lag 3 (r = -0.62" in text
    for k in (2, 4, 5):
        assert f"lag {k} (r = " not in text
    assert ("Lags 2, 4 and 5 also pass the correction but add nothing once lag 3 is known (partial p ≥ 0.05): probably echoes "
            "of lag 3 created by first differences.") in text


def test_the_box_with_several_kept_lags_says_which_echo_goes_with_which():
    ccf = pd.DataFrame({"lag": [3, 4, 7, 8], "n": 100, "spearman_r": [-0.6, 0.3, 0.25, -0.5], "p_value": 1e-4, "p_bh": 1e-3,
                        "r_toward_adverse": [0.6, -0.3, -0.25, 0.5], "echo_of": [None, 3, 8, None],
                        "partial_r": [None, 0.05, 0.04, -0.4], "partial_p": [None, 0.6, 0.7, 1e-4], "partial_n": [None, 99, 99, 99]})
    text = step_run.describe_result(ccf, {"tests": {"declared": 4, "performed": 4, "not_performed": []}})
    assert "lag 3 (r = " in text and "lag 8 (r = " in text and "lag 4 (r = " not in text
    assert "Lag 4 also passes the correction but adds nothing once the stronger lags are known" in text
    assert "probably an echo of lag 3 created by first differences" in text
    assert "Lag 7 also passes" in text and "probably an echo of lag 8" in text


def test_the_chart_marks_the_echoes_apart_and_not_by_colour_alone(demo_out):
    ccf = pd.read_csv(demo_out / "ccf.csv")
    fig = step_run.ccf_figure(ccf, 0.05, adverse_direction="decrease", known_lag=3)
    traces = {t.name: t for t in fig.data}
    echo = traces["passes, probable echo of a stronger lag"]
    assert sorted(echo.x) == [2, 4, 5] and list(echo.text) == ["≈"] * 3
    assert "echo of lag" in echo.hovertemplate and [c[-1] for c in echo.customdata] == [3, 3, 3]
    kept = next(t for n, t in traces.items() if n.startswith("✓ passes"))
    assert list(kept.x) == [3] and list(kept.text) == ["✓"]
    assert echo.marker.color != kept.marker.color


def test_the_verdict_lists_the_echoes_and_the_other_lags_apart():
    v = {"recovered": True, "known_lag": 3, "top_lag": 3, "p_bh_at_lag": 1e-19, "r_toward_adverse_at_lag": 0.62,
         "lags_significant_after_bh": [2, 3, 4, 5, 9], "probable_echoes": [{"lag": 2, "echo_of": 3}, {"lag": 4, "echo_of": 3},
                                                                          {"lag": 5, "echo_of": 3}], "alpha": 0.05}
    text = step_run.describe_verdict(v)
    assert "Other lags also pass the correction: 2, 4, 5 (probable echoes of lag 3)" in text
    assert "9" in text.split("(probable echoes of lag 3)")[1]          # the lag that is not an echo, said apart
    only = {**v, "lags_significant_after_bh": [2, 3, 4, 5]}
    assert step_run.describe_verdict(only).endswith("Other lags also pass the correction: 2, 4, 5 (probable echoes of lag 3).")


def test_the_demo_verdict_carries_the_echoes(demo_out):
    verdict = known_truth.verify(demo_out)
    assert verdict["recovered"] and verdict["alpha"] == 0.05
    assert verdict["probable_echoes"] == [{"lag": 2, "echo_of": 3}, {"lag": 4, "echo_of": 3}, {"lag": 5, "echo_of": 3}]
    assert "2, 4, 5 (probable echoes of lag 3)" in step_run.describe_verdict(verdict)


def test_the_limits_name_the_echo_and_the_autocorrelation_of_this_run():
    run = {"download_manifest": None, "parameters": {"driver_diff_acf1": -0.374}}
    joined = " ".join(step_run.limits(run))
    assert ("A first difference spreads one real lag onto its neighbours with the opposite sign (month-to-month changes of the "
            "driver are negatively autocorrelated here: -0.37)") in joined
    assert "reading aid, not a test, and changes no count" in joined
    assert "-0.37" not in " ".join(step_run.limits({"download_manifest": None, "parameters": {"driver_diff_acf1": -0.2}}))
    assert "negatively autocorrelated here: -0.20" in " ".join(step_run.limits({"download_manifest": None,
                                                                                 "parameters": {"driver_diff_acf1": -0.2}}))
    positive = " ".join(step_run.limits({"download_manifest": None, "parameters": {"driver_diff_acf1": 0.1}}))
    assert "negatively" not in positive and "+0.10" in positive


# --- the study's alpha ---------------------------------------------------------------------------------------------------

def test_a_study_with_alpha_001_changes_the_result_box_and_the_verdict(tmp_path, monkeypatch):
    folder = _demo_study(tmp_path / "a", alpha=0.01)
    out = _run(folder, tmp_path / "out", monkeypatch, runners=())
    ccf = pd.read_csv(out / "ccf.csv").set_index("lag")
    run = json.loads((out / "run.json").read_text())
    assert run["parameters"]["alpha"] == 0.01
    text = step_run.describe_result(ccf.reset_index(), run)
    assert "(p corrected < 0.01)" in text and "lag 3 (r = " in text
    assert "Lag 2" not in text and "Lag 5" not in text and "lag 2 (r =" not in text      # 2 and 5 pass at 0.05, not at 0.01
    assert sorted(ccf.index[ccf["p_bh"] < 0.01]) == [3, 4] and pd.isna(ccf.loc[2, "echo_of"])     # not marked: it does not pass
    verdict = known_truth.verify(out)
    assert verdict["alpha"] == 0.01 and verdict["lags_significant_after_bh"] == [3, 4] and verdict["recovered"]
    said = step_run.describe_verdict(verdict)
    assert "2" not in said.split("Other lags")[1].split("(")[0]
    fig = step_run.ccf_figure(ccf.reset_index(), run["parameters"]["alpha"])
    assert any("p corrected < 0.01" in t.name for t in fig.data)


def test_the_verdict_says_the_alpha_it_was_judged_with():
    v = {"recovered": False, "known_lag": 3, "top_lag": 3, "p_bh_at_lag": 0.03, "r_toward_adverse_at_lag": 0.3,
         "lags_significant_after_bh": [], "alpha": 0.01}
    assert "corrected p is 0.03, not below 0.01" in step_run.describe_verdict(v)
    assert "not below 0.05" in step_run.describe_verdict({k: x for k, x in v.items() if k != "alpha"})


def test_the_result_box_reads_alpha_from_the_run():
    ccf = pd.DataFrame({"lag": [1, 2], "n": 50, "spearman_r": [-0.4, 0.2], "p_value": [0.001, 0.02], "p_bh": [0.002, 0.03],
                        "r_toward_adverse": [0.4, -0.2]})
    tests = {"declared": 2, "performed": 2, "not_performed": []}
    strict = step_run.describe_result(ccf, {"tests": tests, "parameters": {"alpha": 0.01}})
    loose = step_run.describe_result(ccf, {"tests": tests, "parameters": {"alpha": 0.05}})
    assert "lag 2 (r = " not in strict and "lag 2 (r = " in loose
    assert "No lag passes the Benjamini-Hochberg correction (p corrected < 0.001)" in step_run.describe_result(
        ccf, {"tests": tests, "parameters": {"alpha": 0.001}})


# --- the panel of the heatwave lags --------------------------------------------------------------------------------------

def _rows(echo_of):
    return pd.DataFrame({"variable": "response", "lag": [2, 3, 4], "spearman_r": [0.2, -0.6, 0.3], "p_value": [1e-3, 1e-9, 1e-4],
                         "p_bh": [0.01, 1e-8, 0.001], "p_bh_all": [0.02, 1e-7, 0.004], "n": 150, "min_detectable_r": 0.2,
                         "echo_of": echo_of, "partial_r": [0.01, None, -0.02], "partial_p": [0.8, None, 0.7],
                         "partial_n": [149, None, 149]})


def test_the_panel_says_and_draws_the_echoes():
    rows = _rows([3, None, 3])
    head = lag_panel.headline(rows, "Fertility", "decrease", 0.05)
    assert head.startswith("3 of 3 lagged correlations")                       # the count does not change
    assert head.endswith(" Of these, 2 are probable echoes of a stronger lag of their variable (Fertility: lags 2 and 4).")
    sentence = lag_panel.variable_sentence(rows, "response", "Fertility", "decrease", 0.05)
    assert sentence.startswith("Fertility: lags 2, 3, 4 pass the correction")
    assert "lags 2 and 4 are probable echoes of lag 3 (partial p ≥ 0.05 once it is known)" in sentence
    fig = lag_panel.profile_figure(rows, rows.assign(spearman_r=0.0), 0.05, None)
    bars = fig.data[0]
    assert list(bars.text) == ["≈", lag_panel.STAR, "≈"]
    assert [c[-1] for c in bars.customdata] == ["<br>probable echo of lag 3", "", "<br>probable echo of lag 3"]
    assert "%{customdata[3]}" in bars.hovertemplate and bars.marker.color[0] != bars.marker.color[1]
    none = _rows([None, None, None])
    assert "echo" not in lag_panel.headline(none, "Fertility", "decrease", 0.05)
    assert "echo" not in lag_panel.variable_sentence(none, "response", "Fertility", "decrease", 0.05)
    assert list(lag_panel.profile_figure(none, none, 0.05, None).data[0].text) == [lag_panel.STAR] * 3


def test_the_panel_limit_names_the_echo_with_the_autocorrelation_of_the_heatwave_changes():
    text = lag_panel.echo_limit(-0.41)
    assert "negatively autocorrelated here: -0.41" in text and "reading aid, not a test, and changes no count" in text
    assert "negatively" not in lag_panel.echo_limit(0.05)


def test_the_help_of_the_significance_level_says_what_follows_it_and_that_only_stationarity_stays_at_005():
    from climate_change_on_sea_urchins import step_advanced
    text = next(o.help for o in step_advanced.OPTIONS if o.path == ("analysis", "alpha"))
    assert "the first result of step 3" in text and "the verdict on the test series included" in text
    assert "stay at" not in text                                   # no part but stationarity is held at a fixed level
    assert "The stationarity tests use the conventional 0.05, independent of the study's level" in text
    assert "the KPSS p is tabulated only between 0.01 and 0.10" in text
