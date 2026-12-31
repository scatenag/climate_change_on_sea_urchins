"""M1.9, family F4 (events and years): `mhw_lag_extra` (superposed epoch analysis around the heatwave peaks, mixed-effects model
after the events) and `mhw_lag_annual` (annual heatwave metrics against the annual response, by lag in years) run by
`ccsu-run-study` on a synthetic study of 22 years, checked against independent computations from the files the command writes;
their panels' sentences from the values; the panels drawn from a real run. Livorno's pipeline is untouched (golden master)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
import yaml
from scipy import stats
from statsmodels.stats.multitest import multipletests

from climate_change_on_sea_urchins import mhw_lag_annual, mhw_lag_extra, panels, run_study, study_frames
from climate_change_on_sea_urchins.panels import mhw_lag_annual as annual_panel, mhw_lag_extra as extra_panel
from climate_change_on_sea_urchins.study_spec import StudySpecError, load_study
from test_run_study import CLOCK, _write_study

START, END = "1995-01-01", "2016-12-31"
BASELINE = (1995, 2004)
HOT_YEARS = range(2003, 2017)          # one summer heatwave a year, mostly outside the baseline


# --- a synthetic study of 22 years with a summer heatwave most years ---------------------------------------------------------

def _sst(seed=5, bumps=True, noise_sd=0.05):
    days = pd.date_range(START, END, freq="D")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, noise_sd, len(days))
    anomaly = np.zeros(len(days))
    for i in range(1, len(days)):
        anomaly[i] = 0.9 * anomaly[i - 1] + noise[i]
    t = 18 + 6 * np.sin(2 * np.pi * (days.dayofyear.to_numpy() - 110) / 365.25) + anomaly
    if bumps:
        for y in HOT_YEARS:
            start = pd.Timestamp(f"{y}-06-20") + pd.Timedelta(days=int(rng.integers(0, 50)))
            at = (days >= start) & (days < start + pd.Timedelta(days=14))
            t[at] += 2.5 * np.sin(np.linspace(0.2, np.pi - 0.2, int(at.sum())))
    return pd.DataFrame({"Datetime": days.strftime("%Y-%m-%d"), "Temperature": t})


def _seasonal(month: int) -> float:
    return 30 + 5 * np.sin(2 * np.pi * (month - 4) / 12)


def _response(seed=2, months=None, effect=None, missing=0.12):
    """One or two determinations per month, 1996-2016, with a seasonal cycle; `effect(month_start)` is added to a month."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in pd.date_range("1996-01-01", "2016-12-01", freq="MS"):
        if rng.random() < missing or (months is not None and m.month not in months):
            continue
        shift = effect(m) if effect else 0.0
        for _ in range(int(rng.integers(1, 3))):
            rows.append((m + pd.Timedelta(days=int(rng.integers(0, 25))), _seasonal(m.month) + shift + float(rng.normal(0, 0.6))))
    return pd.DataFrame(rows, columns=["date", "value"]).assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d"))


def _study(tmp_path, *, adverse="decrease", analysis=None, response=None, sst=None, name="study"):
    spec = _write_study(tmp_path / name / "spec", imputation=False, baseline=BASELINE, study_id="f4-synthetic")
    d = yaml.safe_load(spec.read_text())
    d["responses"][0]["adverse_direction"] = adverse
    d["responses"][0]["unit"] = "%"
    if analysis:
        d["analysis"] = analysis
    spec.write_text(yaml.safe_dump(d, sort_keys=False))
    inputs = tmp_path / name / "inputs"
    inputs.mkdir(parents=True)
    (_sst() if sst is None else sst).to_csv(inputs / "sst_daily.csv", index=False)
    (_response() if response is None else response).to_csv(inputs / "response.csv", index=False)
    out = tmp_path / name / "out"
    assert run_study.run_study(spec, inputs, out, now=CLOCK) == 0, json.loads((out / "progress.json").read_text())["error"]
    return out


def _states(out):
    return {s["id"]: s for s in json.loads((out / "analyses.json").read_text())["analyses"]}


def _files(out):
    monthly = pd.read_csv(out / "dataset" / "monthly.csv", parse_dates=["Datetime"])
    events = pd.read_csv(out / "dataset" / "mhw_events.csv", parse_dates=["start_date", "end_date", "peak_date"])
    return monthly, events


def _real_by_month(monthly):
    """{(year, month): value} of the real measurements (an independent lookup for the checks)."""
    real = monthly[~monthly["response_imputed"].astype(bool) & monthly["response"].notna()]
    return {(d.year, d.month): v for d, v in zip(real["Datetime"], real["response"])}


def _shift(ts, k):
    m = ts.year * 12 + ts.month - 1 + k
    return m // 12, m % 12 + 1


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    """A seasonal response with no effect of the heatwaves."""
    return _study(tmp_path_factory.mktemp("plain"))


@pytest.fixture(scope="module")
def grouped(tmp_path_factory, plain):
    """The same, with an offset of its own for the twelve months after each event (a level per event, what the random
    intercept of the mixed-effects model describes)."""
    _, events = _files(plain)
    rng = np.random.default_rng(11)
    offset = {}
    for end in events["end_date"]:
        d = float(rng.normal(0, 1.5))
        for k in range(1, 13):
            offset[_shift(end, k)] = offset.get(_shift(end, k), 0.0) + d
    return _study(tmp_path_factory.mktemp("grouped"), response=_response(effect=lambda m: offset.get((m.year, m.month), 0.0)))


# --- the superposed epoch analysis --------------------------------------------------------------------------------------

def test_the_composite_is_the_mean_of_the_measurements_at_the_calendar_month_of_each_peak_plus_the_lag(plain):
    monthly, events = _files(plain)
    real = _real_by_month(monthly)
    sea = pd.read_csv(plain / "sea_results.csv")
    assert sea["lag"].tolist() == list(range(-6, 13))
    windows = [[real.get(_shift(p, k)) for k in range(-6, 13)] for p in events["peak_date"]]
    used = [w for w in windows if any(v is not None for v in w)]
    assert len(used) >= mhw_lag_extra.MIN_EVENTS
    for j, lag in enumerate(range(-6, 13)):
        vals = [w[j] for w in used if w[j] is not None]
        row = sea[sea["lag"] == lag].iloc[0]
        assert row["n"] == len(vals) and row["mean_response"] == pytest.approx(np.mean(vals)), lag
    summary = json.loads((plain / "mixed_effects_summary.json").read_text())
    assert summary["sea"]["events_used"] == len(used) and summary["sea"]["events"] == len(events)


def test_the_lags_are_corrected_with_bh_over_the_lags_tested_and_untested_lags_have_no_p(plain):
    sea = pd.read_csv(plain / "sea_results.csv")
    t = sea["tested"].astype(bool)
    assert (t == (sea["n"] >= mhw_lag_extra.MIN_EVENTS_PER_LAG)).all()
    np.testing.assert_allclose(sea.loc[t, "p_bh"], multipletests(sea.loc[t, "boot_p"], method="fdr_bh")[1])
    assert sea.loc[~t, ["boot_p", "p_bh"]].isna().all().all()
    assert (sea["significant"] == (sea["p_bh"] < 0.05)).all()
    fitted = json.loads((plain / "mixed_effects_summary.json").read_text())["status"] == "fitted"
    assert _states(plain)["mhw_lag_extra"]["tests"] == int(t.sum()) + (3 if fitted else 0)


def test_a_seasonal_response_with_summer_heatwaves_and_no_effect_is_not_significant(plain):
    # the response only follows the season and the heatwaves are in summer: a null that ignores the season would find
    # "effects"; the null of the same calendar month in other years must not
    sea = pd.read_csv(plain / "sea_results.csv")
    _, events = _files(plain)
    assert events["peak_date"].dt.month.isin([6, 7, 8, 9]).mean() > 0.8        # the premise: summer heatwaves
    assert not sea["significant"].any(), sea[["lag", "boot_p", "p_bh"]]
    assert (sea["null_mean"] - sea["mean_response"]).abs().max() < 2


def test_an_effect_after_the_peaks_is_found_at_its_lags_and_said_in_the_adverse_direction(tmp_path):
    _, events = _files(_study(tmp_path, name="probe"))           # the events of this SST, to put an effect after them
    after = {_shift(p, k) for p in events["peak_date"] for k in (1, 2)}
    out = _study(tmp_path, response=_response(effect=lambda m: -4.0 if (m.year, m.month) in after else 0.0), name="effect")
    sea = pd.read_csv(out / "sea_results.csv").set_index("lag")
    assert sea.loc[1, "significant"] and sea.loc[2, "significant"]
    assert sea.loc[1, "mean_response"] < sea.loc[1, "boot_p025"]
    summary = json.loads((out / "mixed_effects_summary.json").read_text())
    text = extra_panel.sea_sentence(sea.reset_index(), summary["sea"], "%", -1, 0.05)
    assert "the adverse direction" in text and "below" in text and "after the peak" in text
    # the same data, a study where a higher response is worse: the drop is in the favourable direction
    assert "the favourable direction" in extra_panel.sea_sentence(sea.reset_index(), summary["sea"], "%", 1, 0.05)


def _h0_run(rng, rep, slope):
    """A record like the case's (2003-2026, about half the months measured), a seasonal response with a trend of `slope` sd a
    year and no effect of the heatwaves, and summer heatwaves becoming more frequent (1 to 5 a year, several per summer)."""
    months = pd.date_range("2003-01-01", "2026-06-01", freq="MS")
    t = (months.year - 2003) + (months.month - 1) / 12
    y = np.asarray(30 + 3 * np.sin(2 * np.pi * (months.month - 4) / 12) + slope * t + rng.normal(0, 1, len(months)), float)
    y[rng.random(len(months)) < 0.45] = np.nan
    full = pd.DataFrame({"Datetime": months, mhw_lag_extra.RESPONSE_COL: y, "response_imputed": False})
    peaks = [pd.Timestamp(year=yy, month=int(rng.integers(6, 10)), day=int(rng.integers(1, 28)))
             for yy in range(2003, 2026) for _ in range(rng.poisson(1 + 4 * (yy - 2003) / 22))]
    sea, _ = mhw_lag_extra.sea_in_study(full, pd.DataFrame({"peak_date": peaks}), np.arange(-6, 13), 299, rep, 0.05)
    return sea


def test_the_null_keeps_its_size_with_clustered_events_and_a_trend():
    # under no effect, with several events per summer (they share measurements) and a trend of the response while the events
    # become more frequent, the share of runs with at least one lag significant after BH stays near alpha. The null of one
    # draw per event, from any year of the record, gave 20% without the trend and 72% with it (PR #97 review)
    rng = np.random.default_rng(7)
    runs = [_h0_run(rng, rep, -0.1) for rep in range(40)]
    assert np.mean([s["significant"].any() for s in runs]) <= 0.10
    raw = np.concatenate([s.loc[s["tested"], "boot_p"].to_numpy() for s in runs])
    assert (raw < 0.05).mean() <= 0.08                  # and the raw p of each lag, before the correction


def test_the_same_seed_gives_the_same_null_and_another_seed_another(tmp_path, plain):
    again = _study(tmp_path, name="again")
    other = _study(tmp_path, analysis={"seed": 7}, name="other")
    a, b, c = (pd.read_csv(o / "sea_results.csv") for o in (plain, again, other))
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["boot_p025"], c["boot_p025"])


def test_the_lags_before_and_the_draws_come_from_the_study(tmp_path):
    out = _study(tmp_path, analysis={"max_lag_months": 6, "alpha": 0.1, "sea": {"lags_before_months": 2, "bootstrap": 299}})
    sea = pd.read_csv(out / "sea_results.csv")
    summary = json.loads((out / "mixed_effects_summary.json").read_text())
    info = summary["sea"]
    assert sea["lag"].tolist() == list(range(-2, 7)) and info["bootstrap"] == 299 and info["lags"] == list(range(-2, 7))
    assert summary["alpha"] == 0.1 and (sea["significant"] == (sea["p_bh"] < 0.1)).all()
    assert json.loads((out / "mhw_lag_annual_summary.json").read_text())["alpha"] == 0.1


# --- the mixed-effects model --------------------------------------------------------------------------------------------

def _season(month):
    return {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring", 6: "Summer", 7: "Summer",
            8: "Summer"}.get(month, "Autumn")


def test_a_model_with_no_variance_between_events_gives_no_coefficient_and_says_why(plain):
    # no level of its own after each event: the random intercept is estimated at 0 and its standard errors do not exist. Where
    # the optimiser stops depends on the machine (on the boundary, or a singular matrix): the decision is taken on the estimate
    # and both ways give the same fixed reason
    s = json.loads((plain / "mixed_effects_summary.json").read_text())
    assert s["status"] == "not_fitted"
    assert s["reason"] == mhw_lag_extra.REASON_DEGENERATE
    assert "params" not in s and not (plain / "mixed_effects_predictions.csv").exists()
    assert _states(plain)["mhw_lag_extra"]["tests"] == int(pd.read_csv(plain / "sea_results.csv")["tested"].sum())


def test_a_degenerate_model_gives_the_same_fixed_reason_however_the_optimiser_stops(monkeypatch):
    from types import SimpleNamespace
    rng = np.random.default_rng(0)
    post = pd.DataFrame([{"event_id": e, "month": 24000 + 12 * e + k, "lag_post_end": k, "response": float(rng.normal()),
                          "intensity_max": 1.0 + e / 10, "duration_days": 10.0, "season": _season((7 + k) % 12 + 1),
                          "time_index": e + k / 12} for e in range(12) for k in range(1, 13)])
    finite = pd.Series(0.5, index=["Intercept", *mhw_lag_extra.TESTED_TERMS])
    outcomes = {
        "singular": lambda d: (_ for _ in ()).throw(np.linalg.LinAlgError("Singular matrix")),
        "variance at zero, finite p": lambda d: SimpleNamespace(cov_re=np.array([[1e-9]]), scale=1.0, pvalues=finite,
                                                               converged=True, params=finite, bse=finite),
        "non-finite p": lambda d: SimpleNamespace(cov_re=np.array([[0.5]]), scale=1.0, pvalues=finite.replace(0.5, np.nan),
                                                  converged=True, params=finite, bse=finite)}
    for name, fake in outcomes.items():
        monkeypatch.setattr(mhw_lag_extra, "_fit", fake)
        pred, s = mhw_lag_extra.mixed_in_study(post, 12, 0.05)
        assert pred is None and s["status"] == "not_fitted" and s["reason"] == mhw_lag_extra.REASON_DEGENERATE, name
    monkeypatch.setattr(mhw_lag_extra, "_fit", lambda d: (_ for _ in ()).throw(ValueError("raw text of the exception")))
    _, s = mhw_lag_extra.mixed_in_study(post, 12, 0.05)
    assert s["reason"] == "the model could not be fitted with these data"


def test_the_model_is_fitted_on_the_measurements_after_each_event_and_its_predictions_follow_the_coefficients(grouped):
    plain = grouped
    monthly, events = _files(plain)
    real = _real_by_month(monthly)
    t0 = min(pd.Timestamp(year=y, month=m, day=1) for y, m in real)
    rows = []
    for i, ev in events.iterrows():
        for k in range(1, 13):
            y, m = _shift(ev["end_date"], k)
            if (y, m) in real:
                d = pd.Timestamp(year=y, month=m, day=1)
                rows.append({"event_id": i, "lag_post_end": k, "response": real[(y, m)], "intensity_max": ev["intensity_max"],
                             "duration_days": ev["duration_days"], "season": _season(m), "time_index": (d - t0).days / 365.25,
                             "month": (y, m)})
    post = pd.DataFrame(rows)
    intens = np.percentile(post.drop_duplicates("event_id")["intensity_max"], [10, 50, 90])
    # the tested terms are the quantities shown: intensity from the events' median, months from the first month after
    centred = post.assign(intensity_max=post["intensity_max"] - intens[1], lag_post_end=post["lag_post_end"] - 1)
    fit = smf.mixedlm("response ~ lag_post_end * intensity_max + duration_days + C(season) + time_index", centred,
                      groups=centred["event_id"]).fit(reml=True)
    s = json.loads((plain / "mixed_effects_summary.json").read_text())
    assert s["status"] == "fitted" and s["n_obs"] == len(post) and s["n_events"] == post["event_id"].nunique()
    assert s["centring"] == {"intensity_max": pytest.approx(intens[1]), "lag_post_end": 1}
    shared = int((post["month"].value_counts() > 1).sum())
    assert shared > 0 and s["shared_measurements"] == shared
    assert any(n.startswith(f"mixed-effects model: {shared} measurements enter after more than one event")
               for n in _states(plain)["mhw_lag_extra"]["notes"])
    months = {"Winter": "Dec–Feb", "Spring": "Mar–May", "Summer": "Jun–Aug", "Autumn": "Sep–Nov"}     # the engine's names (ADR-0026)
    for k, v in fit.params.items():
        named = next((k.replace(a, b) for a, b in months.items() if f"[T.{a}]" in k), k)
        assert s["params"][named] == pytest.approx(v, rel=1e-6, abs=1e-8), k
    for t in s["tests"]:
        assert t["p_bonferroni"] == pytest.approx(min(1.0, 3 * fit.pvalues[t["term"]]))
    pred = pd.read_csv(plain / "mixed_effects_predictions.csv")
    assert sorted(pred["intensity_max"].unique()) == pytest.approx(sorted(intens))
    w = post["season"].value_counts(normalize=True)
    season = sum(w.get(x, 0) * fit.params.get(f"C(season)[T.{x}]", 0.0) for x in ("Winter", "Spring", "Summer", "Autumn"))
    p = fit.params
    row = pred[(pred["intensity_percentile"] == 90) & (pred["lag_post_end"] == 4)].iloc[0]
    di = intens[2] - intens[1]
    expected = (p["Intercept"] + p["lag_post_end"] * 3 + p["intensity_max"] * di + p["lag_post_end:intensity_max"] * 3 * di
                + p["duration_days"] * post["duration_days"].median() + p["time_index"] * post["time_index"].median() + season)
    assert row["predicted_response"] == pytest.approx(expected, rel=1e-6)
    # the same model, uncentred: the same curves (centring changes what the coefficients are, not the fit)
    raw = smf.mixedlm("response ~ lag_post_end * intensity_max + duration_days + C(season) + time_index", post,
                      groups=post["event_id"]).fit(reml=True)
    q = raw.params
    assert expected == pytest.approx(q["Intercept"] + q["lag_post_end"] * 4 + q["intensity_max"] * intens[2]
                                     + q["lag_post_end:intensity_max"] * 4 * intens[2] + q["duration_days"] * post["duration_days"].median()
                                     + q["time_index"] * post["time_index"].median()
                                     + sum(w.get(x, 0) * q.get(f"C(season)[T.{x}]", 0.0) for x in ("Winter", "Spring", "Summer", "Autumn")),
                                     rel=1e-4)
    # the tested months-after coefficient is the slope at the median intensity of the uncentred model
    assert p["lag_post_end"] == pytest.approx(q["lag_post_end"] + q["lag_post_end:intensity_max"] * intens[1], rel=1e-4, abs=1e-6)


def test_a_model_without_measurements_in_a_season_is_not_fitted_and_says_why(tmp_path):
    out = _study(tmp_path, response=_response(months=(5, 6, 7, 8, 9, 10, 11), missing=0.0))
    s = json.loads((out / "mixed_effects_summary.json").read_text())
    assert s["status"] == "not_fitted" and "Dec–Feb has 0" in s["reason"]
    assert not (out / "mixed_effects_predictions.csv").exists() and (out / "sea_results.csv").is_file()
    state = _states(out)["mhw_lag_extra"]
    assert state["status"] == "runs" and state["files"] == ["sea_results.csv", "mixed_effects_summary.json"]
    assert any(n.startswith("mixed-effects model not fitted: ") for n in state["notes"])
    assert extra_panel.model_sentence(s, "%", -1).startswith("The mixed-effects model was not fitted: it needs at least")


def test_too_few_heatwaves_turn_the_events_analysis_off_with_the_reason(tmp_path):
    sst = _sst(bumps=False, noise_sd=0.0)
    sst["Temperature"] -= 0.3 * (pd.to_datetime(sst["Datetime"]).dt.year - 1995)      # a sea that cools: two events, at the start
    out = _study(tmp_path, sst=sst)
    s = _states(out)["mhw_lag_extra"]
    assert s["status"] == "not_applicable" and s["reasons"] == ["it needs at least 10 heatwave events, and the study has 2"]
    assert not (out / "sea_results.csv").exists() and not (out / "mixed_effects_summary.json").exists()


# --- the annual analysis ------------------------------------------------------------------------------------------------

def _independent_grid(out, min_months=6, max_lag=3):
    monthly, _ = _files(out)
    sst = pd.read_csv(out / "dataset" / "daily.csv", parse_dates=["Datetime"])
    per_year = sst.dropna(subset=["Temperature"]).groupby(sst["Datetime"].dt.year).size()
    complete = {int(y) for y, n in per_year.items() if n == (366 if y % 4 == 0 else 365)}
    annual = pd.read_csv(out / "dataset" / "mhw_annual.csv").set_index("year")
    real = monthly[~monthly["response_imputed"].astype(bool) & monthly["response"].notna()]
    g = real.groupby(real["Datetime"].dt.year)["response"]
    resp = {int(y): v for y, v in g.mean().items() if g.count()[y] >= min_months and y in complete}
    rows = []
    for pred in mhw_lag_annual.PREDICTORS:
        for lag in range(max_lag + 1):
            def metric(y):
                if y - lag not in complete:
                    return np.nan
                if y - lag not in annual.index:
                    return 0.0 if pred != "max_intensity" else np.nan           # a complete year without events
                return annual.loc[y - lag, pred] if annual.loc[y - lag, "event_count"] > 0 or pred != "max_intensity" else np.nan
            pairs = [(y, resp[y], metric(y)) for y in sorted(resp) if not np.isnan(metric(y))]
            if len(pairs) < 8:
                continue
            ys = np.array([p[0] for p in pairs], float)
            a, b = np.array([p[1] for p in pairs]), np.array([p[2] for p in pairs], float)
            det = lambda v: v - np.polyval(np.polyfit(ys, v, 1), ys)
            rho, p = stats.spearmanr(det(a), det(b))
            rows.append({"predictor": pred, "lag_years": lag, "n": len(pairs), "rho_detrended": rho, "p_detrended": p})
    grid = pd.DataFrame(rows)
    grid["p_detrended_fdr"] = multipletests(grid["p_detrended"], method="fdr_bh")[1]
    return grid, sorted(resp)


def test_the_annual_grid_is_spearman_on_detrended_complete_years_with_bh(plain):
    got = pd.read_csv(plain / "mhw_lag_annual.csv")
    expected, years = _independent_grid(plain)
    m = got.merge(expected, on=["predictor", "lag_years"], suffixes=("", "_x"))
    assert len(m) == len(got) == len(expected)
    for c in ("n", "rho_detrended", "p_detrended", "p_detrended_fdr"):
        np.testing.assert_allclose(m[c], m[f"{c}_x"], rtol=1e-9, err_msg=c)
    s = json.loads((plain / "mhw_lag_annual_summary.json").read_text())
    assert s["years_used"] == years and s["tests"] == len(got) == _states(plain)["mhw_lag_annual"]["tests"]
    assert {y["year"] for y in s["years_left_out"]}.isdisjoint(years)


def test_the_strongest_cell_is_searched_in_the_adverse_direction_of_the_study(tmp_path, plain):
    dec = json.loads((plain / "mhw_lag_annual_summary.json").read_text())
    inc = json.loads((_study(tmp_path, adverse="increase") / "mhw_lag_annual_summary.json").read_text())
    grid = pd.read_csv(plain / "mhw_lag_annual.csv")
    for s, sign in ((dec, -1), (inc, 1)):
        cand = grid[sign * grid["rho_detrended"] > 0]
        if cand.empty:
            assert s["best_signal"] is None and s["verdict"] == "no_association_in_the_adverse_direction"
            continue
        top = cand.sort_values("p_detrended").iloc[0]
        b = s["best_signal"]
        assert (b["predictor"], b["lag_years"]) == (top["predictor"], top["lag_years"]) and sign * b["rho_detrended_spearman"] > 0
        assert len(s["pairs"]) == b["n"] and all(p["predictor_year"] == p["year"] - b["lag_years"] for p in s["pairs"])


def test_no_cell_in_the_adverse_direction_is_said_not_a_crash():
    grid = pd.DataFrame({"predictor": ["a", "b"], "lag_years": [0, 1], "rho_detrended": [0.3, 0.1], "p_detrended": [0.2, 0.6]})
    assert mhw_lag_annual.best_signal(grid, -1) is None
    assert mhw_lag_annual.best_signal(grid, 1)["predictor"] == "a"
    s = {"years_used": list(range(2000, 2014)), "tests": 2, "best_signal": None, "alpha": 0.05, "min_pairs": 8}
    assert annual_panel.sentence(s).endswith("No pair goes in the adverse direction (more heatwave exposure, a worse response): "
                                             "nothing to pick.")


def test_a_year_missing_from_the_annual_table_is_never_paired_with_the_year_beyond_it():
    response = pd.Series([1.0, 2.0, 3.0], index=[2004, 2006, 2007])
    metric = pd.Series([10.0, 11.0, 13.0], index=[2003, 2004, 2006])            # 2005 is missing
    j = mhw_lag_annual._pairs(response, metric, 1, [2004, 2006, 2007])
    assert j.to_dict("index") == {2004: {"ec": 1.0, "m": 10.0}, 2007: {"ec": 3.0, "m": 13.0}}   # 2006 is not paired with 2004


def test_years_too_few_turn_the_annual_analysis_off_with_the_reason(tmp_path):
    out = _study(tmp_path, analysis={"annual": {"years": [2005, 2012]}})
    s = _states(out)["mhw_lag_annual"]
    assert s["status"] == "not_applicable"
    assert s["reasons"] == ["it needs at least 12 complete years with at least 6 measured months of the response, and the study has 8"]
    assert not (out / "mhw_lag_annual.csv").exists()


def test_a_study_without_heatwaves_has_both_analyses_off_with_their_reasons(tmp_path):
    from test_run_study import _write_inputs
    spec = _write_study(tmp_path / "s")
    _write_inputs(tmp_path / "in")                     # six years of a smooth SST: no heatwave
    assert run_study.run_study(spec, tmp_path / "in", tmp_path / "out", now=CLOCK) == 0
    s = _states(tmp_path / "out")
    assert s["mhw_lag_annual"]["reasons"] == ["it needs heatwave events, and the study has none"]
    assert s["mhw_lag_extra"]["reasons"] == ["it needs at least 10 heatwave events, and the study has 0"]


def test_the_minimum_of_measured_months_and_the_lags_come_from_the_study(tmp_path):
    out = _study(tmp_path, analysis={"annual": {"min_response_months": 12, "max_lag_years": 1}}, response=_response(missing=0.02))
    s = json.loads((out / "mhw_lag_annual_summary.json").read_text())
    _, years = _independent_grid(out, min_months=12, max_lag=1)
    assert s["years_used"] == years and sorted(pd.read_csv(out / "mhw_lag_annual.csv")["lag_years"].unique()) == [0, 1]
    assert any(y["reason"] == "11 measured months, fewer than 12" for y in s["years_left_out"])


# --- the study fields ---------------------------------------------------------------------------------------------------

def test_the_new_fields_have_their_defaults_and_are_validated(tmp_path):
    spec = load_study(_write_study(tmp_path / "s"))
    assert (spec.analysis.sea.lags_before_months, spec.analysis.sea.bootstrap) == (6, 999)
    assert (spec.analysis.annual.years, spec.analysis.annual.min_response_months, spec.analysis.annual.max_lag_years) == (None, 6, 3)
    for bad in ({"annual": {"years": [2010, 2005]}}, {"annual": {"max_lag_years": 6}}, {"sea": {"bootstrap": 10}},
                {"sea": {"lag_before": 3}}):
        path = _write_study(tmp_path / f"bad{len(str(bad))}")
        d = yaml.safe_load(path.read_text())
        d["analysis"] = bad
        path.write_text(yaml.safe_dump(d))
        with pytest.raises(StudySpecError):
            load_study(path)


# --- the panels ---------------------------------------------------------------------------------------------------------

def test_the_model_sentence_comes_from_the_values():
    s = {"status": "fitted", "n_obs": 120, "n_events": 14, "max_lag_months": 12, "centring": {"intensity_max": 1.234, "lag_post_end": 1},
         "tests": [{"term": "lag_post_end", "coef": -0.5, "p_bonferroni": 0.01, "significant": True},
                   {"term": "intensity_max", "coef": -1.25, "p_bonferroni": 0.6, "significant": False},
                   {"term": "lag_post_end:intensity_max", "coef": 0.0, "p_bonferroni": 1.0, "significant": False}]}
    text = extra_panel.model_sentence(s, "%", -1)
    assert text.startswith("120 measurements in the 12 months after 14 events.")
    assert "For an event of median intensity (1.23 °C), the response moves 0.5 % per month toward the adverse direction" in text
    assert "(significant, Bonferroni p = 0.01)" in text
    assert ("In the first month after the event, each °C more of peak intensity shifts the response by -1.25 % "
            "(not significant, Bonferroni p = 0.6)") in text
    assert "moves 0.5 % per month away from the adverse direction" in extra_panel.model_sentence(s, "%", 1)


def test_the_composite_sentence_says_when_nothing_is_significant_and_when_nothing_is_tested():
    # the lowest p (lag -1) is not the largest departure (lag 0): the sentence names the departure it describes
    sea = pd.DataFrame({"lag": [-1, 0, 1], "n": [8, 9, 3], "mean_response": [9.9, 9.0, 8.0], "null_mean": [10.0, 10.0, 10.0],
                        "p_bh": [0.2, 0.3, np.nan], "tested": [True, True, False]})
    info = {"events_used": 12, "min_events_per_lag": 5}
    text = extra_panel.sea_sentence(sea, info, "1", -1, 0.05)
    assert text.startswith("12 heatwave events; 0 of 2 lags tested differ from chance after the correction for 2 tests")
    assert "The largest departure, not significant, is in the month of the peak: 1 below" in text
    assert "nothing was tested" in extra_panel.sea_sentence(sea.assign(tested=False), info, "1", -1, 0.05)


def test_the_annual_sentence_comes_from_the_values():
    s = {"years_used": list(range(2000, 2016)), "tests": 16, "alpha": 0.05, "min_pairs": 8,
         "best_signal": {"predictor": "total_mhw_days", "lag_years": 1, "n": 15, "rho_detrended_spearman": -0.55,
                         "p_detrended_spearman": 0.03, "p_detrended_fdr_bh": 0.4, "min_detectable_r": 0.66}}
    text = annual_panel.sentence(s)
    assert text.startswith("16 complete years (2000–2015), 16 pairs of a heatwave metric and a lag tested")
    assert "heatwave days, 1 year before (ρ = -0.55, p = 0.03, 15 years)" in text and "does not survive the correction" in text
    assert "about 0.66 or stronger" in text
    s["best_signal"]["p_detrended_fdr_bh"] = 0.01
    assert "It survives the Benjamini-Hochberg correction over the 16 tests" in annual_panel.sentence(s)
    s["tests"] = 0
    assert "nothing was tested" in annual_panel.sentence(s)


def test_the_panels_render_from_the_files_of_a_real_run(grouped):
    from streamlit.testing.v1 import AppTest
    plain = grouped
    assert json.loads((plain / "mixed_effects_summary.json").read_text())["status"] == "fitted"      # every chart is drawn
    script = (f"from pathlib import Path\nimport json\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(plain)!r})\nstates = json.loads((out / 'analyses.json').read_text())['analyses']\n"
              f"panels.render_sections(out, states)\n")
    at = AppTest.from_string(script, default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Heatwaves and response" in at.radio[0].options
    at.radio[0].set_value("Heatwaves and response").run()
    assert not at.exception, [e.value for e in at.exception]
    shown = " ".join(str(m.value) for m in at.markdown)
    sea = pd.read_csv(plain / "sea_results.csv")
    summary = json.loads((plain / "mixed_effects_summary.json").read_text())
    assert extra_panel.sea_sentence(sea, summary["sea"], "%", -1, 0.05) in shown
    assert extra_panel.model_sentence(summary, "%", -1) in shown
    assert annual_panel.sentence(json.loads((plain / "mhw_lag_annual_summary.json").read_text())) in shown
    assert "Strongest pair" in [m.label for m in at.metric] or json.loads((plain / "mhw_lag_annual_summary.json").read_text())["best_signal"] is None
    assert panels.panel("mhw_lag_extra").SECTION == panels.panel("mhw_lag_annual").SECTION == "Heatwaves and response"


def test_the_exploratory_warning_is_shown_only_for_an_exploratory_verdict(tmp_path, grouped):
    import shutil
    from streamlit.testing.v1 import AppTest
    out = tmp_path / "out"
    shutil.copytree(grouped, out)
    path = out / "mhw_lag_annual_summary.json"
    s = json.loads(path.read_text())
    if s["best_signal"] is None:
        s["best_signal"] = {"predictor": "event_count", "lag_years": 0, "n": 14, "rho_detrended_spearman": -0.2,
                            "rho_detrended": -0.2, "p_detrended": 0.5, "p_detrended_fdr": 0.9, "min_detectable_r": 0.6}
        s["robustness"] = {"jackknife_frac_below_alpha": 0.0}
    script = (f"from pathlib import Path\nfrom climate_change_on_sea_urchins import panels\n"
              f"panels.panel('mhw_lag_annual').render(Path({str(out)!r}), {{}})\n")
    shown = {}
    for verdict, p, fdr in (("no_signal_beyond_trend", 0.4, 0.9), ("exploratory_suggestive", 0.01, 0.4)):
        s["best_signal"].update(p_detrended_spearman=p, p_detrended=p, p_detrended_fdr_bh=fdr, p_detrended_fdr=fdr)
        s["verdict"] = verdict
        path.write_text(json.dumps(s))
        at = AppTest.from_string(script, default_timeout=60).run()
        assert not at.exception, [e.value for e in at.exception]
        shown[verdict] = [w.value for w in at.warning]
    assert not any(w.startswith("Exploratory") for w in shown["no_signal_beyond_trend"])
    assert any(w.startswith("Exploratory") for w in shown["exploratory_suggestive"])


def test_the_annual_table_of_a_study_without_events_has_its_complete_years_with_zero_events():
    days = pd.date_range("2001-01-01", "2003-12-31", freq="D")
    out = study_frames.complete_years(pd.DataFrame(), pd.DataFrame({"Datetime": days, "Temperature": 20.0}))
    assert out["year"].tolist() == [2001, 2002, 2003]
    assert (out[list(study_frames.ANNUAL_COUNTS)] == 0).all().all()


def test_the_two_analyses_run_in_seconds_on_twenty_years(tmp_path, plain):
    from climate_change_on_sea_urchins import dataset_builder
    spec = load_study(_write_study(tmp_path / "s", imputation=False, baseline=BASELINE))
    monthly, _ = _files(plain)
    ds_sst = pd.read_csv(plain / "dataset" / "daily.csv", parse_dates=["Datetime"])[["Datetime", "Temperature"]]
    resp = monthly.loc[~monthly["response_imputed"].astype(bool) & monthly["response"].notna(), ["Datetime", "response"]]
    resp = resp.rename(columns={"response": "value"}).assign(ci_upper=np.nan, ci_lower=np.nan, n=1)
    ds = dataset_builder.build_dataset(sst=ds_sst, response=resp, imputation=None, baseline=BASELINE)
    run = study_frames.StudyRun(spec=spec, frames=study_frames.frames_from_dataset(ds, ds_sst), out=tmp_path)
    for fn in (mhw_lag_extra.run_in_study, mhw_lag_annual.run_in_study):
        t = time.perf_counter()
        fn(run)
        assert time.perf_counter() - t < 60, fn.__module__
