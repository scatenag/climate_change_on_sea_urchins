"""The results at a glance: one card per section of the results page, and the headline of each analysis.

Everything comes from `analyses.json` and from the files each analysis wrote: how many analyses of the section ran and how many are
off or failed, the tests they performed (their own count, `tests` in analyses.json), and how many of their results pass the
correction each analysis applies, counted only where the analysis writes which results pass it (the Pettitt breaks of the regime
shift are descriptive, and the analyses without a correction for many tests have no count). The headline of an analysis is the
sentence its own panel writes first (the panel's sentence function, on the same files); an analysis whose panel has no such function
has no headline here. Nothing is chosen among the tests: no result is put forward as "the" finding.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import (changepoint, correlations, cu_speciation, dlnm, forecast, heatwaves, mhw_analysis, mhw_annual_changepoint,
               mhw_lag_annual, mhw_lag_extra, negative_control, period_split, regime_shift, stationarity, theme, thermal_legacy,
               timeseries)


def _json(out: Path, name: str) -> dict:
    return json.loads((out / name).read_text())


def _parameters(out: Path) -> dict:
    return _json(out, "run.json")["parameters"]


# ── the headline of each analysis: the first sentence its panel writes, from the same files ──────────────────────────────────

def _mhw_analysis(out: Path) -> str:
    p, s = _parameters(out), _json(out, "mhw_analysis_summary.json")
    return mhw_analysis.headline(pd.read_csv(out / "ccf_results_diff.csv"), p["response_label"], p["adverse_direction"], s["alpha"])


def _mhw_lag_extra(out: Path) -> str:
    p, s = _parameters(out), _json(out, "mixed_effects_summary.json")
    return mhw_lag_extra.sea_sentence(pd.read_csv(out / "sea_results.csv"), s["sea"], p["response_unit"],
                                      mhw_lag_extra.adverse_sign(p["adverse_direction"]), s["alpha"])


def _correlations(out: Path) -> str:
    pairs, summary = correlations.read(out)
    names = {s: theme.series_name(s, summary["response_label"]) for s in summary["periods"]["all"]["series"]}
    return correlations.summary_sentence(pairs.assign(a=pairs["a"].map(names), b=pairs["b"].map(names)), "all")


def _changepoint(out: Path) -> str | None:
    res, p = _json(out, "changepoint_response.json"), _parameters(out)
    monthly = res["monthly_series"]
    if "not_performed" in monthly:
        return f"Monthly series not tested: {monthly['not_performed']}."
    return changepoint.summary(monthly, p["response_label"], p["response_unit"], p["adverse_direction"])


def _regime_shift(out: Path) -> str | None:
    response, heat = regime_shift.qlr_breaks(out)
    return regime_shift.distance_sentence(response, heat, _json(out, "regime_shift_summary.json")["response_label"])


HEADLINES = {
    "heatwaves": lambda out: heatwaves.summary(*_events_and_baseline(out)),
    "timeseries": lambda out: timeseries.overview(_json(out, "timeseries_summary.json")),
    "period_split": lambda out: period_split.overview(_json(out, "period_tests.json")),
    "correlations": _correlations,
    "stationarity": lambda out: stationarity.summary(_json(out, "stationarity_results.json")),
    "mhw_analysis": _mhw_analysis,
    "mhw_lag_extra": _mhw_lag_extra,
    "mhw_lag_annual": lambda out: mhw_lag_annual.sentence(_json(out, "mhw_lag_annual_summary.json")),
    "mhw_annual_changepoint": lambda out: mhw_annual_changepoint.summary(_json(out, "mhw_annual_changepoint.json")["variants"][0]),
    "thermal_legacy": lambda out: thermal_legacy.sentence(_json(out, "thermal_legacy_summary.json")),
    "cu_speciation": lambda out: cu_speciation.sentence(_json(out, "cu_speciation_summary.json"), _parameters(out)["response_label"]),
    "regime_shift": _regime_shift,
    "changepoint": _changepoint,
    "negative_control": lambda out: negative_control.summary(_json(out, "negative_control.json")),
    "forecast": lambda out: forecast.summary_sentence(_json(out, "forecast_summary.json")),
    "dlnm": lambda out: dlnm.test_sentence(_json(out, "dlnm_summary.json")),
}


def _events_and_baseline(out: Path):
    events, manifest = heatwaves.read(out)
    return events, manifest["baseline"]


def headline(analysis_id: str, out: Path) -> str | None:
    """The first sentence the panel of the analysis writes, from its files; None when its panel has no sentence function."""
    fn = HEADLINES.get(analysis_id)
    return fn(out) if fn else None


# ── how many results pass the correction: only where the analysis writes which results pass it ──────────────────────────────

def _families(out: Path, name: str) -> int:
    """The results that pass, summed over the inferential families the analysis records (`tests.families[].significant`)."""
    return sum(int(f.get("significant", 0)) for f in _json(out, name)["tests"].get("families", []) if f.get("inferential"))


def _thermal(out: Path) -> int:
    s = _json(out, "thermal_legacy_summary.json")
    return sum(int(w[k] < s["alpha"]) for w in s["per_window"] for k in ("p_bonferroni", "partial_p_bonferroni")
               if w.get(k) is not None)


def _lag_extra(out: Path) -> int:
    sea, s = pd.read_csv(out / "sea_results.csv"), _json(out, "mixed_effects_summary.json")
    return int(sea["significant"].fillna(False).astype(bool).sum()) + sum(int(bool(t.get("significant"))) for t in s.get("tests") or [])


PASSING = {
    "timeseries": lambda out: int(_json(out, "timeseries_summary.json")["trend_tests"].get("significant_bh") or 0),
    "mhw_analysis": lambda out: _families(out, "mhw_analysis_summary.json"),
    "mhw_robustness": lambda out: _families(out, "mhw_robustness_summary.json"),
    "mhw_lag_extra": _lag_extra,
    "mhw_lag_annual": lambda out: int((pd.read_csv(out / "mhw_lag_annual.csv")["p_detrended_fdr"]
                                       < _json(out, "mhw_lag_annual_summary.json")["alpha"]).sum()),
    "mhw_annual_changepoint": lambda out: sum(int(v["p_bonferroni"] < v["alpha"]) for v in _json(out, "mhw_annual_changepoint.json")["variants"]
                                              if v.get("p_bonferroni") is not None),
    "thermal_legacy": _thermal,
}


def passing(analysis_id: str, out: Path) -> int | None:
    """How many results of the analysis pass the correction it applies; None when the analysis does not write which pass."""
    fn = PASSING.get(analysis_id)
    return fn(out) if fn else None


# ── one card per section ─────────────────────────────────────────────────────────────────────────────────────────────────────

def section_cards(out: Path, grouped: dict[str, list[dict]]) -> list[dict]:
    """For each section with something to show (`grouped`: the entries of panels.render_sections, data panels as {"id": ...}):
    the analyses that ran, are off and failed, the tests performed, the results that pass a correction and in how many analyses
    that count is written, and the first headline of the section (its first entry that has one)."""
    cards = []
    for section, entries in grouped.items():
        if not entries:
            continue
        states = [e for e in entries if "status" in e]
        ran = [s for s in states if s["status"] == "runs"]
        counts = {s["id"]: passing(s["id"], out) for s in ran}
        first = next((h for e in entries if e.get("status", "runs") == "runs" and (h := headline(e["id"], out))), None)
        cards.append({"section": section, "ran": len(ran), "off": sum(s["status"] == "not_applicable" for s in states),
                      "failed": sum(s["status"] == "failed" for s in states),
                      "tests": sum(int(s.get("tests") or 0) for s in ran),
                      "passing": sum(c for c in counts.values() if c is not None),
                      "counted": sum(c is not None for c in counts.values()), "headline": first})
    return cards
