"""
QLR/AR(1) changepoint detection: a second, more conservative test for a
mean-shift in a univariate series, complementing (not replacing) the
Pettitt test already reported by regime_shift.py.

Where regime_shift.pettitt() answers "when did the series' mean level
change" with a single non-parametric rank test applied directly to the raw
series, this module asks the same question through a parametric lens that
accounts for serial correlation: a Quandt (1960) Likelihood Ratio test for
an unknown breakpoint, after Cochrane-Orcutt AR(1) prewhitening. It also
reports significance (parametric bootstrap p-value) and a location
confidence interval (residual bootstrap) for the break itself, neither of
which the plain Pettitt test provides.

Algorithm, in this exact order:
  (i)   auxiliary Pettitt split of the raw series -- internal only, used to
        seed step (ii); never reported as a result on its own.
  (ii)  residuals of the two-mean model centered on that split; AR(1)
        estimate phi = Pearson correlation of the residuals against
        themselves lagged by one step.
  (iii) Cochrane-Orcutt whitening of the RAW series: y*_t = y_t - phi*y_{t-1}
        for t = 2..n -- the first observation is lost, so positions on the
        whitened series are remapped (+1) when reported against the
        original series.
  (iv)  Quandt F statistic over trimmed candidate breakpoints on the
        whitened series; take the maximum and its position.
  (v)   significance via a parametric bootstrap under the no-break AR(1)
        null (same phi, no mean shift).
  (vi)  90% CI on the break position via a residual bootstrap of the
        two-mean model on the whitened series.

The public function, qlr_ar1_changepoint(), operates on any univariate
sequence (uniform or non-uniform spacing, treated purely ordinally) --
besides EC50 here, it is meant for reuse on the negative-control series and
on the annual MHW metric.

Applied here to the two EC50 representations cited in the manuscript: the
monthly regularised series (data/ec50_sheets.csv, 163 months with >=1 real
determination) and the full-resolution ordinal sequence of individual
bioassay determinations (data/ec50_raw.csv). The manuscript treats the
monthly series as the primary changepoint analysis (fully reproducible: its
163 dates are unique, so its order is unambiguous) and the ordinal sequence
as a secondary check that does not resolve the month.

The ordinal sequence is NOT a well-defined object on its own: many
determinations record only the month, so ~110 of the 295 rows share a
Datetime with at least one other row, and their relative order is not
implied by the data. Sorting by Datetime alone leaves that order to
whatever the sort implementation does with ties -- which is not guaranteed
stable across pandas versions, and differs from one arbitrary choice to
another rather than converging on a single "true" order (verified: phi
ranged 0.246-0.315 and the winning break-month split 65/35 between
September and June across 300 random within-date permutations). This
module therefore requires data/ec50_raw.csv to be sorted by (Datetime, ID)
-- ID being the source sheet's own row order, the only tiebreaker available
that isn't itself arbitrary -- and fails loudly if it isn't (see run()).
This fixes reproducibility (same input -> same output, always) but does
NOT make the resulting break-month meaningful on its own; only the YEAR is
treated as a finding here, consistently with the manuscript.

regime_shift.py is untouched: its own Pettitt break stays where it is, and
uses its own (0-indexed) convention, unrelated to the internal auxiliary
split used here.

Output: results/<study_id>/changepoint_response.json
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from .common import default_results_dir, RESPONSE_COL, in_window, load_ec50_raw, load_ec50_monthly

# Windows (V2.2): the QLR/AR(1) search -- AR(1) fit, F statistics,
# bootstrap -- is statistic, computed on the window's observations alone
# (monthly series and per-trial sequence); nothing here is construction.
SUPPORTS_WINDOW = True

DEFAULT_B = 3000
DEFAULT_SEED = 0
TRIM = 0.15


def _pettitt_split(y):
    """Pettitt (1979) rank-based single-changepoint estimate.

    Returns a 1-indexed split point t* (1 <= t* <= n-1): the first t*
    observations are 'pre', the rest 'post'.

    Internal only -- this seeds the AR(1) residuals in step (ii) and is
    never reported on its own. Note this uses a different index convention
    from regime_shift.pettitt() (which returns the 0-indexed argmax
    directly, fine for that module's own use); the two are independent,
    self-contained implementations of the same 1979 test.
    """
    y = np.asarray(y, float)
    n = len(y)
    r = stats.rankdata(y)
    U = np.array([2 * r[:t].sum() - t * (n + 1) for t in range(1, n + 1)])
    # argmax(|U|) is a 0-indexed position into an array whose i-th entry is
    # U evaluated at t = i+1, so the split point is that index plus one.
    t_star = int(np.argmax(np.abs(U))) + 1
    return min(max(t_star, 1), n - 1)


def _two_mean_ssr(y, k):
    """Residual sum of squares of a two-mean (step) model split at k."""
    pre, post = y[:k], y[k:]
    resid = np.concatenate([pre - pre.mean(), post - post.mean()])
    return float((resid ** 2).sum())


def _quandt_f(y, candidates):
    """Max Quandt F statistic over candidate two-mean breakpoints in y."""
    n = len(y)
    grand_resid = y - y.mean()
    ssr_restricted = float((grand_resid ** 2).sum())
    best_f, best_k = -np.inf, candidates[0]
    for k in candidates:
        ssr_free = _two_mean_ssr(y, k)
        f = ((ssr_restricted - ssr_free) / 1.0) / (ssr_free / (n - 2))
        if f > best_f:
            best_f, best_k = f, k
    return best_f, best_k


def qlr_ar1_changepoint(y, trim=TRIM, B=DEFAULT_B, seed=DEFAULT_SEED):
    """Quandt Likelihood Ratio changepoint test on an AR(1)-corrupted
    mean-shift series. See module docstring for the algorithm.

    Parameters
    ----------
    y : array-like of float
        Univariate series in order.
    trim : float
        Fraction of the whitened series excluded from each side when
        searching for the break: candidates run from floor(trim*n) up to
        (but excluding) ceil((1-trim)*n), n = length of the whitened series.
    B : int
        Bootstrap replicates, used for both the parametric-null p-value and
        the residual-bootstrap CI.
    seed : int
        RNG seed. Required for reproducibility across runs -- without a
        fixed seed, results are not comparable run to run.

    Returns a dict: n, phi, F_max, break_index (0-indexed into the
    ORIGINAL series y), p_value, ci90_lo_index, ci90_hi_index, B, seed.
    """
    y = np.asarray(y, float)
    n0 = len(y)
    rng = np.random.default_rng(seed)

    # (i) auxiliary Pettitt split -> internal only
    k0 = _pettitt_split(y)

    # (ii) residuals of the two-mean model at k0; phi = Pearson correlation
    # of the residuals against themselves lagged by one step. This is
    # deliberately NOT sum(r_t*r_{t-1}) / sum(r_t**2) on globally-centered
    # residuals (the "textbook" no-intercept OLS estimator): the two differ
    # by a few thousandths on real data, because these residuals are
    # two-piece (pre/post) demeaned, not globally demeaned, so their overall
    # mean isn't exactly zero and the two normalisations diverge slightly.
    pre, post = y[:k0], y[k0:]
    resid0 = np.concatenate([pre - pre.mean(), post - post.mean()])
    phi = float(np.corrcoef(resid0[:-1], resid0[1:])[0, 1])

    # (iii) Cochrane-Orcutt whitening of the RAW series (not the residuals).
    # y*_t = y_t - phi*y_{t-1}, t = 2..n -> loses the first observation, so
    # index j in the whitened series corresponds to index j+1 in y.
    ystar = y[1:] - phi * y[:-1]
    n = len(ystar)

    # (iv) Quandt F over the trimmed interior of the whitened series.
    lo = int(np.floor(trim * n))
    hi = int(np.ceil((1 - trim) * n))
    candidates = list(range(max(1, lo), min(n - 1, hi - 1) + 1))
    f_obs, k_star = _quandt_f(ystar, candidates)
    break_index = k_star + 1  # remap to the original series' indexing

    # (v) parametric bootstrap under the no-break AR(1) null. F is a ratio
    # of two SSRs, so it is invariant to the scale of the simulated series
    # -- the innovation standard deviation used here (fixed at 1) has no
    # bearing on the resulting distribution of F, only phi does.
    f_sims = np.empty(B)
    for b in range(B):
        eps = rng.normal(0.0, 1.0, size=n0)
        sim = np.empty(n0)
        sim[0] = eps[0]
        for t in range(1, n0):
            sim[t] = phi * sim[t - 1] + eps[t]
        sim_star = sim[1:] - phi * sim[:-1]
        f_b, _ = _quandt_f(sim_star, candidates)
        f_sims[b] = f_b
    p_value = float((np.sum(f_sims >= f_obs) + 1) / (B + 1))

    # (vi) 90% CI via residual bootstrap of the two-mean model fitted at
    # k_star on the whitened series, refitting the Quandt F each time.
    fitted = np.concatenate([
        np.full(k_star, ystar[:k_star].mean()),
        np.full(n - k_star, ystar[k_star:].mean()),
    ])
    resid_star = ystar - fitted
    boot_ks = np.empty(B, dtype=int)
    for b in range(B):
        resampled = fitted + rng.choice(resid_star, size=n, replace=True)
        _, kb = _quandt_f(resampled, candidates)
        boot_ks[b] = kb
    ci_lo, ci_hi = np.percentile(boot_ks, [5, 95])

    return {
        "n": n0,
        "phi": phi,
        "F_max": float(f_obs),
        "break_index": int(break_index),
        "p_value": p_value,
        "ci90_lo_index": int(round(ci_lo)) + 1,
        "ci90_hi_index": int(round(ci_hi)) + 1,
        "B": B,
        "seed": seed,
    }


def _apply_to_dated_series(dates, values, B, seed, ordering=None):
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    res = qlr_ar1_changepoint(values, B=B, seed=seed)

    def _date_at(idx):
        idx = min(max(idx, 0), len(dates) - 1)
        return dates.iloc[idx].date().isoformat()

    out = {
        "n": res["n"],
        "phi": res["phi"],
        "F_max": res["F_max"],
        "break_index": res["break_index"],
        "break_date": _date_at(res["break_index"]),
        "p_value": res["p_value"],
        "ci90_lo_date": _date_at(res["ci90_lo_index"]),
        "ci90_hi_date": _date_at(res["ci90_hi_index"]),
        "B": res["B"],
        "seed": res["seed"],
    }
    if ordering is not None:
        out["ordering"] = ordering
    return out


def run(B=DEFAULT_B, seed=DEFAULT_SEED, results=None, window=None):
    results = results if results is not None else default_results_dir()
    # (Datetime, ID), not Datetime alone -- see module docstring: ~110 of
    # 295 rows tie on Datetime, and that tie order changes phi/F/the winning
    # break by enough to matter (measured: phi 0.246-0.315, break split
    # 65/35 between September/June across 300 random within-date orderings).
    # load_ec50_raw() already sorts this way and renames the response column
    # to RESPONSE_COL.
    raw = load_ec50_raw()
    monthly = load_ec50_monthly()  # months are unique, no tie issue
    raw = raw[in_window(raw["Datetime"], window)].reset_index(drop=True)
    monthly = monthly[in_window(monthly["Datetime"], window)].reset_index(drop=True)

    ordinal = _apply_to_dated_series(
        raw["Datetime"], raw[RESPONSE_COL].values, B, seed, ordering="Datetime, then ID")
    monthly_res = _apply_to_dated_series(monthly["Datetime"], monthly[RESPONSE_COL].values, B, seed)
    # Counts and the break year in the note come from the data actually
    # analysed (the window's, when there is one), never from literals.
    n_tied = int(raw["Datetime"].duplicated(keep=False).sum())
    summary = {
        "ordinal_sequence": ordinal,
        "monthly_series": monthly_res,
        "note": (
            f"The monthly series is the primary changepoint analysis: its {len(monthly)} "
            "dates are unique, so its order (and therefore phi/F/break) is "
            "unambiguous and fully reproducible. The ordinal (full-resolution) "
            f"sequence is a secondary check only: ~{n_tied} of its {len(raw)} rows share a "
            "Datetime (many determinations record only the month), so its "
            "order is not implied by the data and requires the explicit "
            "(Datetime, ID) tiebreak above to even be reproducible -- with "
            "that fixed, its break-MONTH remains sensitive to which of many "
            "equally-valid tie orders is chosen (see module docstring)."
        ),
    }

    # Generic file name: the response's identity never goes into an output's
    # name (a label may hold characters unfit for one -- docs/adr/0000, item 6).
    with (results / "changepoint_response.json").open("w") as f:
        json.dump(summary, f, indent=2)

    o, m = summary["ordinal_sequence"], summary["monthly_series"]
    print(f"✓ changepoint (QLR/AR(1)): ordinal n={o['n']} break={o['break_date']} "
          f"phi={o['phi']:+.4f} F={o['F_max']:.1f} p={o['p_value']:.4f} | "
          f"monthly n={m['n']} break={m['break_date']} phi={m['phi']:+.4f} "
          f"F={m['F_max']:.1f} p={m['p_value']:.4f}")


# --- the generic engine (M1.9, family F3; choices PROVISIONAL in ADR-0025) ---------------------------------------------

MIN_N = 30          # below this a series is not tested: with trim 0.15 fewer than ~20 candidate positions are left


def dated_part(dates, values, B, seed, adverse_sign, alpha):
    """The QLR/AR(1) test of one dated sequence (in its order), with what a reader needs next to it: the last observation
    before the break, the means on each side, whether the change goes toward the declared adverse direction, and the
    sequence itself (for the chart). Significant: p below the study's `analysis.alpha`."""
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    values = np.asarray(values, float)
    res = _apply_to_dated_series(dates, values, B, seed)
    k = res["break_index"]
    pre, post = values[:k], values[k:]
    return {**res, "trim": TRIM, "alpha": alpha, "significant": bool(res["p_value"] < alpha),
            "last_before_date": dates.iloc[k - 1].date().isoformat(),
            "mean_before": float(pre.mean()), "mean_after": float(post.mean()),
            "toward_adverse": bool(np.sign(post.mean() - pre.mean()) == adverse_sign),
            "dates": [d.date().isoformat() for d in dates], "values": [float(v) for v in values]}


def _months_between(dates) -> int:
    """Months without an observation between the first and the last month of a monthly series."""
    d = pd.DatetimeIndex(dates)
    span = (d.max().year - d.min().year) * 12 + d.max().month - d.min().month + 1
    return int(span - len(d))


def run_in_study(run):
    """The generic engine (M1.9): the QLR/AR(1) change-point test on the study's response, written to
    `changepoint_response.json` in `run.out`.

    Two sequences, as in the pipeline: the monthly series of the months with a real measurement (primary; always, whatever
    the granularity of the response) and the sequence of the individual determinations (secondary, only with a per-trial
    response), ordered on their date and then on the line of the file (`tie_order: file_order`); with `tie_order: none` and
    repeated dates the sequence has no order and is not tested. A sequence with fewer than MIN_N values is not tested.
    The bootstrap draws come from `analysis.breaks.bootstrap`, the seed from `analysis.seed`; the trim is 0.15."""
    from .study_frames import AnalysisNotApplicable, AnalysisOutcome, Note
    response, B, seed, sign = run.response, run.spec.analysis.breaks.bootstrap, run.seed, run.adverse_sign
    alpha = run.spec.analysis.alpha
    real = run.frames.real.sort_values("Datetime")
    real = real[real["response"].notna()]
    src = response.source
    monthly = ordinal = None
    reasons = {}
    if len(real) >= MIN_N:
        monthly = dated_part(real["Datetime"], real["response"], B, seed, sign, alpha)
        monthly["months_without_measurement"] = _months_between(real["Datetime"])
    else:
        reasons["monthly_series"] = f"the response has {len(real)} months with a measurement, fewer than {MIN_N}"
    obs = run.observations
    if getattr(src, "granularity", None) != "per_trial" or obs is None:
        reasons["ordinal_sequence"] = "the response gives one value per period: the monthly series is its only sequence"
    else:
        obs = obs[obs["value"].notna()].sort_values(["Datetime", "line"])
        tied = int(obs["Datetime"].duplicated(keep=False).sum())
        if len(obs) < MIN_N:
            reasons["ordinal_sequence"] = f"the response has {len(obs)} individual determinations, fewer than {MIN_N}"
        elif tied and src.tie_order == "none":
            reasons["ordinal_sequence"] = (f"{tied} determinations share their date with another one and the study declares "
                                           "no order for them (tie_order: none)")
        else:
            ordinal = dated_part(obs["Datetime"], obs["value"], B, seed, sign, alpha)
            ordinal.update(ordering="date, then line of the file", n_tied=tied, temporal_resolution=src.temporal_resolution)
    if monthly is None and ordinal is None:
        raise AnalysisNotApplicable("; ".join(reasons.values()))
    summary = {"response_label": response.label, "adverse_direction": response.adverse_direction, "primary": "monthly_series",
               "monthly_series": monthly or {"not_performed": reasons["monthly_series"]},
               "ordinal_sequence": ordinal or {"not_performed": reasons["ordinal_sequence"]}}
    (run.out / "changepoint_response.json").write_text(json.dumps(summary, indent=2))
    notes = [Note(f"{'monthly series' if k == 'monthly_series' else 'sequence of the determinations'}: not tested, {r}", "data")
             for k, r in reasons.items()]
    return AnalysisOutcome(files=["changepoint_response.json"], tests=(monthly is not None) + (ordinal is not None), notes=notes)


if __name__ == "__main__":
    run()
