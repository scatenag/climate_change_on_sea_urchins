"""The distributed-lag non-linear model (DLNM, Gasparrini 2011) of one study in the generic engine (M1.9, ADR-0025, PROVISIONAL).

Livorno's DLNM stays `scripts/mhw_lag_analysis.R` (its numbers do not change). Here the same model family runs on a study's own
dataset, in R, in a separate process that reads only one file this module writes and writes only into a temporary folder: no
path of Livorno, no `common` state. Differences from Livorno's script, on purpose (M1-9-METODO §16):

- the cross-basis is built on the **complete monthly grid**, so a lag is a month, not a row; a month whose exposure is missing
  stays missing, and a month without the full history of `max_lag_months` + 1 months of exposure is left out of the model (Livorno
  sets a missing heatwave metric to 0, issue #38, and drops the months without a response before building the lags);
- the response is the measured months only: a filled month is never a datum of the model;
- the degrees of freedom are those of the study (`analysis.dlnm`, default 3 x 3: 9 coefficients, the number of columns R
  reports); the knots of the exposure are on its positive values; the lags are the study's;
- one test: the likelihood ratio of the model with and without the cross-basis, against circular time shifts of the exposure
  (a null that keeps the autocorrelation of both series; a chi-square reference rejects far too often with autocorrelated
  residuals); the effects by lag are descriptive;
- the effect is in the units of the response (`cumulative_effect`): with a gaussian model it is not a relative risk.

When `Rscript` or the packages `dlnm` and `mgcv` are not on this machine, the analysis is off with that reason (analyses.py),
never a crash.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

R_SCRIPT = Path(__file__).resolve().parent / "r" / "dlnm_study.R"
R_PACKAGES = ("dlnm", "mgcv")
R_TIMEOUT_S = 300           # below the 10 minutes the app gives one analysis (ADR-0018)
MIN_MONTHS_USED = 120       # measured months with the full exposure history
MIN_EXPOSED_MONTHS = 24     # months with an exposure above 0: the exposure-response curve needs a support
MIN_EVENTS = 10
CI_LEVEL = 0.95             # dlnm's default intervals
FILES = ("dlnm_lag_profile.csv", "dlnm_results.csv", "dlnm_slice_lag.csv", "dlnm_summary.json")
EXPOSURE_LABELS = {"mhw_peak_intensity": "monthly peak heatwave intensity above the threshold (°C)",
                   "mhw_days": "heatwave days in the month",
                   "mhw_cum_intensity": "cumulative heatwave intensity above the threshold in the month (°C·days)"}


def r_available() -> bool:
    """Rscript is on the PATH and loads the packages the model needs (a fact of this machine)."""
    rscript = shutil.which("Rscript")
    if rscript is None:
        return False
    load = "suppressPackageStartupMessages({" + "; ".join(f"library({p})" for p in R_PACKAGES) + "})"
    try:
        done = subprocess.run([rscript, "-e", load], capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def model_frame(full: pd.DataFrame, exposure: str) -> pd.DataFrame:
    """One row per month of a contiguous grid (from the first to the last month of `full`): year, month, the exposure as it
    is (missing stays missing) and the response of the measured months only."""
    f = full.sort_values("Datetime")
    grid = pd.DataFrame({"Datetime": pd.date_range(f["Datetime"].min(), f["Datetime"].max(), freq="MS")})
    f = grid.merge(f, on="Datetime", how="left")
    measured = f["response"].where(~f["response_imputed"].fillna(True).astype(bool))
    return pd.DataFrame({"Datetime": f["Datetime"], "year": f["Datetime"].dt.year, "month": f["Datetime"].dt.month,
                         "exposure": f[exposure].astype(float), "response": measured.astype(float)})


def usable(frame: pd.DataFrame, max_lag: int) -> np.ndarray:
    """The months the model can use: a measured response and an exposure in each of the month and the `max_lag` before it."""
    known = frame["exposure"].notna().astype(int)
    history = known.rolling(max_lag + 1, min_periods=max_lag + 1).sum() == max_lag + 1
    return (history & frame["response"].notna()).to_numpy()


def slice_lags(max_lag: int) -> list[int]:
    """The lags of the exposure-response slices: 0, a quarter, half, three quarters and all of the maximum lag."""
    return sorted({int(round(max_lag * q)) for q in (0, 0.25, 0.5, 0.75, 1)})


def history(frame: pd.DataFrame, max_lag: int) -> np.ndarray:
    """The months the model sees: each usable month and the `max_lag` before it."""
    ok = usable(frame, max_lag)
    seen = np.zeros(len(frame), dtype=bool)
    for lag in range(max_lag + 1):
        seen[: len(frame) - lag] |= ok[lag:]
    return seen


def events_seen(frame: pd.DataFrame, max_lag: int, events: pd.DataFrame) -> int:
    """The heatwave events whose peak falls in a month the model sees."""
    if events.empty:
        return 0
    months = set(frame.loc[history(frame, max_lag), "Datetime"].dt.to_period("M"))
    return int(pd.to_datetime(events["peak_date"]).dt.to_period("M").isin(months).sum())


def check(frame: pd.DataFrame, max_lag: int, n_events: int) -> None:
    """Raise AnalysisNotApplicable when the data of the study cannot carry the model (M1-9-METODO §16, minimums). The exposed
    months and `n_events` count only the months the model sees (`history`)."""
    from .study_frames import AnalysisNotApplicable
    n = int(usable(frame, max_lag).sum())
    if n < MIN_MONTHS_USED:
        raise AnalysisNotApplicable(f"it needs at least {MIN_MONTHS_USED} measured months with the exposure of that month and "
                                    f"of the {max_lag} before it, and the study has {n}")
    exposed = int((frame.loc[history(frame, max_lag), "exposure"] > 0).sum())
    if exposed < MIN_EXPOSED_MONTHS:
        raise AnalysisNotApplicable(f"it needs at least {MIN_EXPOSED_MONTHS} months with a heatwave exposure above 0 among the "
                                    f"months it uses, and the study has {exposed}")
    if n_events < MIN_EVENTS:
        raise AnalysisNotApplicable(f"it needs at least {MIN_EVENTS} heatwave events in the months it uses, and the study has "
                                    f"{n_events}")


def fit(frame: pd.DataFrame, *, max_lag: int, var_df: int, lag_df: int, surrogates: int, seed: int,
        workdir: Path) -> dict[str, pd.DataFrame]:
    """Run the R model on `frame` in a separate process; its tables (surface, profile, slices, summary)."""
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript is not on the PATH")
    frame[["year", "month", "exposure", "response"]].to_csv(workdir / "input.csv", index=False, na_rep="NA")
    done = subprocess.run([rscript, str(R_SCRIPT), str(workdir / "input.csv"), str(workdir), str(max_lag), str(var_df),
                           str(lag_df), ",".join(map(str, slice_lags(max_lag))), str(surrogates), str(seed)],
                          capture_output=True, text=True, timeout=R_TIMEOUT_S)
    if done.returncode != 0:
        tail = " ".join(done.stderr.strip().splitlines()[-3:])
        # the paths of this machine stay out of what the page shows
        tail = tail.replace(str(workdir), "<work folder>").replace(str(R_SCRIPT), "<the model's script>")
        raise RuntimeError(f"the R model failed: {tail}")
    return {name: pd.read_csv(workdir / f"{name}.csv") for name in ("surface", "profile", "slices", "summary")}


def run_in_study(run):
    """The generic engine: the DLNM of the study's heatwave exposure (`analysis.dlnm.exposure`) on its measured response, lags
    0..`analysis.max_lag_months`, written to the four FILES in `run.out`. One test (the likelihood ratio)."""
    from .study_frames import AnalysisOutcome
    choice = run.spec.analysis.dlnm
    max_lag = run.spec.analysis.max_lag_months
    frame = model_frame(run.frames.full, choice.exposure)
    n_events = events_seen(frame, max_lag, run.frames.events)
    check(frame, max_lag, n_events)
    expected = usable(frame, max_lag)
    with tempfile.TemporaryDirectory(prefix="ccsu-dlnm-") as tmp:
        tables = fit(frame, max_lag=max_lag, var_df=choice.var_df, lag_df=choice.lag_df, surrogates=choice.surrogates,
                     seed=run.seed, workdir=Path(tmp))
    s = tables["summary"].iloc[0]
    if int(s["n_used"]) != int(expected.sum()):
        raise RuntimeError(f"the R model used {int(s['n_used'])} months, the engine expected {int(expected.sum())}")
    if int(s["columns"]) != choice.var_df * choice.lag_df:
        raise RuntimeError(f"the cross-basis has {int(s['columns'])} columns, the study asks for {choice.var_df * choice.lag_df}")
    profile, sign = tables["profile"], run.adverse_sign
    excludes_zero = profile[(profile["ci_lower"] > 0) | (profile["ci_upper"] < 0)]["lag"].astype(int).tolist()
    used = frame.loc[expected, "Datetime"]
    final = profile.iloc[-1]
    summary = {
        "exposure": choice.exposure, "exposure_label": EXPOSURE_LABELS[choice.exposure], "max_lag_months": max_lag,
        "var_df": choice.var_df, "lag_df": choice.lag_df, "coefficients": int(s["columns"]), "lag_degree": int(s["lag_degree"]),
        "model": f"response ~ cross-basis(exposure: natural spline, knots on the positive exposures; lag: B-spline of degree "
                 f"{int(s['lag_degree'])} with an intercept) + cyclic spline of the calendar month (k = 6) + linear year; "
                 "gaussian, REML",
        "centred_at": 0, "ci_level": CI_LEVEL, "alpha": run.spec.analysis.alpha,
        "months_used": int(s["n_used"]), "first_month": f"{used.min():%Y-%m}", "last_month": f"{used.max():%Y-%m}",
        "months_on_the_grid": int(len(frame)), "measured_months": int(frame["response"].notna().sum()),
        "exposed_months_in_history": int(s["exposed_months"]), "events": n_events,
        "intensity_ref": float(s["intensity_ref"]), "intensity_max": float(s["intensity_max"]),
        "test": {"name": "likelihood ratio of the model with and without the cross-basis (ML), against circular time shifts "
                         "of the exposure", "statistic": float(s["lr_statistic"]), "df": float(s["lr_df"]),
                 "p_value": float(s["p_value"]), "surrogates": int(s["surrogates"]),
                 "surrogates_at_least_as_large": int(s["surrogates_at_least"]), "null_median": float(s["null_median"]),
                 "seed": run.seed, "inferential": True},
        "lags_whose_cumulative_ci_excludes_0": excludes_zero,
        "final_cumulative_effect": float(final["cumulative_effect"]),
        "final_ci": [float(final["ci_lower"]), float(final["ci_upper"])],
        "final_toward_adverse": bool(sign * final["cumulative_effect"] > 0),
        "response_label": run.response.label, "response_unit": run.response.unit,
        "adverse_direction": run.response.adverse_direction,
    }
    profile.to_csv(run.out / "dlnm_lag_profile.csv", index=False)
    tables["surface"].to_csv(run.out / "dlnm_results.csv", index=False)
    tables["slices"].to_csv(run.out / "dlnm_slice_lag.csv", index=False)
    (run.out / "dlnm_summary.json").write_text(json.dumps(summary, indent=2))
    notes = [f"exposure: {EXPOSURE_LABELS[choice.exposure]}; {summary['months_used']} measured months from "
             f"{summary['first_month']} to {summary['last_month']} have the exposure of the {max_lag} months before them; "
             "a month without it is left out, no missing exposure is set to 0",
             f"cross-basis of {choice.var_df} x {choice.lag_df} degrees of freedom ({summary['coefficients']} coefficients); the "
             f"effects by lag are descriptive, the test is the one likelihood ratio, its p from {choice.surrogates} circular "
             f"time shifts of the exposure (seed {run.seed}), which keep the autocorrelation of both series"]
    return AnalysisOutcome(files=list(FILES), tests=1, notes=notes)
