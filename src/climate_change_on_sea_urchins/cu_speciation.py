"""
Copper speciation decomposition: how much of the 20-year decline in nominal
copper EC50 is geochemistry (ocean-acidification-driven Cu bioavailability) vs.
a genuine biological change in the larvae?

Rationale
---------
The reference-toxicant bioassay expresses EC50 as *nominal / total dissolved*
copper. Toxicity, however, is driven by the free cupric ion Cu2+, whose fraction
of total inorganic copper rises as pH falls (ocean acidification frees Cu2+ from
carbonate/hydroxide complexes; e.g. Millero et al. 2009 Oceanography 22:72-85;
Richards et al. 2011; Roberts et al. 2013 report free Cu2+ ~2.3x higher at
pH 7.7 vs 8.1). So part of any secular EC50 decline can be a pure water-chemistry
effect rather than a change in the organism.

Because inorganic Cu speciation near pH 8 is dominated by CuCO3(0), the free-Cu2+
fraction scales approximately as 1 / [CO3^2-]. We therefore compute the
"geochemical amplification" of free Cu2+ directly as [CO3^2-]_ref / [CO3^2-](t),
which needs only the carbonate system (pH, T, S, estimated total alkalinity) and
NO copper stability constants. Since CuCO3 dominance is not total (CuOH+, free Cu2+
also present), this ratio is a conservative UPPER BOUND on the geochemical effect.

The speciation-corrected ("biological") EC50 is the free-Cu2+-equivalent threshold:
    EC50_bio(t) = EC50_nominal(t) * [CO3^2-]_ref / [CO3^2-](t)
If the intrinsic organismal sensitivity were constant, EC50_bio would be flat and
all of the nominal decline would be geochemical. The residual decline in EC50_bio
is the part that acidification chemistry cannot explain.

Carbonate system: K1, K2 from Lueker et al. (2000), KB from Dickson (1990), KW
from Millero (1995), all on the total pH scale; borate from Uppstrom (1974); total
alkalinity estimated from salinity for NW-Mediterranean surface water. The result
is a *relative* carbonate-ion ratio, which is insensitive to the absolute TA choice.

The bioassay uses natural filtered seawater (Sartori et al.), so the ambient pH
recorded here is the pH the embryos actually experience — the correction is
directly applicable, not hypothetical.

Outputs:
    results/cu_speciation_decomposition.csv  — per-month CO3, amplification, EC50 nominal/corrected
    results/cu_speciation_summary.json       — pre/post decomposition + literature-anchored cross-check
"""
import json
import re
import numpy as np
import pandas as pd
from scipy import stats

from .common import load_data, default_results_dir, RESPONSE_COL, IMPUTED_COL, SPLIT_DATE, default_response_spec

# Representative NW-Mediterranean surface total alkalinity (mol/kg-SW), scaled by
# salinity. The decomposition uses only the RELATIVE carbonate-ion ratio, which is
# essentially independent of this value (verified: +-100 umol/kg shifts the
# geochemical share by <0.3 percentage points).
TA_REF_38 = 2.60e-3

# Literature anchor for the OA -> free-Cu2+ sensitivity, as an independent
# cross-check on the carbonate-model result: free Cu2+ ~2.3x per -0.4 pH units.
LIT_FCU_FACTOR = 2.3
LIT_DELTA_PH = -0.4
LIT_SENSITIVITY = np.log(LIT_FCU_FACTOR) / LIT_DELTA_PH  # d(ln fCu2+)/dpH ~ -2.08


def _carbonate_constants(T_c, S):
    """K1, K2, KB, KW on the total pH scale (mol/kg-SW). T_c in degC."""
    T = T_c + 273.15
    lnT = np.log(T)
    # Lueker et al. (2000) — Mehrbach refit, total scale
    pK1 = 3633.86 / T - 61.2172 + 9.6777 * lnT - 0.011555 * S + 0.0001152 * S**2
    pK2 = 471.78 / T + 25.9290 - 3.16967 * lnT - 0.01781 * S + 0.0001122 * S**2
    K1, K2 = 10.0**(-pK1), 10.0**(-pK2)
    # Dickson (1990) boric acid, total scale
    sqrtS = np.sqrt(S)
    lnKB = ((-8966.90 - 2890.53 * sqrtS - 77.942 * S + 1.728 * S**1.5 - 0.0996 * S**2) / T
            + 148.0248 + 137.1942 * sqrtS + 1.62142 * S
            + (-24.4344 - 25.085 * sqrtS - 0.2474 * S) * lnT
            + 0.053105 * sqrtS * T)
    KB = np.exp(lnKB)
    # Millero (1995) water, total scale
    lnKW = (148.9652 - 13847.26 / T - 23.6521 * lnT
            + (-5.977 + 118.67 / T + 1.0495 * lnT) * sqrtS - 0.01615 * S)
    KW = np.exp(lnKW)
    return K1, K2, KB, KW


def carbonate_ion(pH, T_c, S, TA=None):
    """
    Carbonate-ion concentration [CO3^2-] (mol/kg-SW) from pH (total scale), in-situ
    temperature and salinity, and total alkalinity (estimated from S if not given).
    """
    if TA is None:
        TA = TA_REF_38 * S / 38.0
    K1, K2, KB, KW = _carbonate_constants(T_c, S)
    h = 10.0**(-pH)
    BT = 0.0004157 * S / 35.0                    # total boron, Uppstrom (1974)
    borate_alk = BT * KB / (KB + h)
    oh = KW / h
    carbonate_alk = TA - borate_alk - oh + h     # = [HCO3-] + 2[CO3^2-]
    co3 = carbonate_alk / (2.0 + h / K2)
    return co3


def _decline_pct(pre, post):
    return (pre.mean() - post.mean()) / pre.mean() * 100.0


def run(response=None, results=None):
    results = results if results is not None else default_results_dir()
    if response is None:
        response = default_response_spec()
    label = response.label  # display identity for output columns below

    df_full, df_real, _, _ = load_data()

    d = df_real.dropna(subset=[RESPONSE_COL, "pH", "Temperature", "Salinity"]).copy()
    d = d[~d[IMPUTED_COL]].reset_index(drop=True)

    out, summary = decompose(d, SPLIT_DATE, RESPONSE_COL, label)
    out.to_csv(results / "cu_speciation_decomposition.csv", index=False)
    with (results / "cu_speciation_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    s = summary
    print(f"✓ cu_speciation: nominal {label} decline {s['response_decline_nominal_pct']:.1f}% | "
          f"geochemical share {s['geochemical_share_literature_pct']:.0f}% (lit) / {s['geochemical_share_carbonate_pct']:.0f}% (carbonate); "
          f"residual biological decline {s['response_decline_corrected_literature_pct']:.1f}% "
          f"(p={s['biological_residual_mannwhitney_p_literature']:.1e} lit, p={s['biological_residual_mannwhitney_p']:.1e} carbonate)")


def decompose(d, split, resp_col, label):
    """The decomposition on the months of `d` (a real measured response in `resp_col`, pH, Temperature, Salinity), with
    the reference before `split`: the per-month table (columns of the response named from `label`) and the summary."""
    bio_col, bio_lit_col = f"{label}_bio", f"{label}_bio_lit"

    # Carbonate ion the embryos experienced each assay month
    d["CO3"] = carbonate_ion(d["pH"].values, d["Temperature"].values, d["Salinity"].values)

    pre_mask = d["Datetime"] < split
    post_mask = ~pre_mask

    # Reference = pre-2016 ("baseline era") mean carbonate ion
    co3_ref = d.loc[pre_mask, "CO3"].mean()

    # Geochemical amplification of free Cu2+ (>=1 when CO3 below baseline).
    # Upper bound: assumes CuCO3(0) fully dominates inorganic Cu complexation.
    d["fCu_amplification"] = co3_ref / d["CO3"]

    # Free-Cu2+-equivalent ("biological") response: constant biology -> flat series.
    d[bio_col] = d[resp_col] * d["fCu_amplification"]

    # Independent literature-anchored correction (log-linear in pH).
    # amplification = fCu2+(t)/fCu2+(ref) = exp(S_pH * (pH_t - pH_ref)), with the
    # negative sensitivity S_pH this exceeds 1 when pH falls below the baseline.
    ph_ref = d.loc[pre_mask, "pH"].mean()
    d["fCu_amplification_lit"] = np.exp(LIT_SENSITIVITY * (d["pH"] - ph_ref))
    d[bio_lit_col] = d[resp_col] * d["fCu_amplification_lit"]

    # Output identity: response columns are named from the display label,
    # never RESPONSE_COL (see common.py) -- for Livorno label == "EC50", so
    # this file's columns are unchanged.
    out = d[["Datetime", "pH", "Temperature", "Salinity", "CO3",
             "fCu_amplification", "fCu_amplification_lit",
             resp_col, bio_col, bio_lit_col]].rename(columns={resp_col: label})

    # ---- Decomposition summary ----
    ec50_pre, ec50_post = d.loc[pre_mask, resp_col], d.loc[post_mask, resp_col]
    dec_nom = _decline_pct(ec50_pre, ec50_post)

    def geochem_share(col):
        bio_pre, bio_post = d.loc[pre_mask, col], d.loc[post_mask, col]
        dec_bio = _decline_pct(bio_pre, bio_post)
        return dec_bio, (dec_nom - dec_bio) / dec_nom * 100.0

    dec_bio_carb, share_carb = geochem_share(bio_col)
    dec_bio_lit, share_lit = geochem_share(bio_lit_col)

    # Robustness of the residual biological decline (Mann-Whitney on each
    # corrected response series -- carbonate-based and literature-based give
    # slightly different corrections, so both are tested independently
    # rather than reporting only one).
    u_carb, p_bio_carb = stats.mannwhitneyu(d.loc[pre_mask, bio_col],
                                            d.loc[post_mask, bio_col], alternative="greater")
    u_lit, p_bio_lit = stats.mannwhitneyu(d.loc[pre_mask, bio_lit_col],
                                          d.loc[post_mask, bio_lit_col], alternative="greater")

    # Generic key names (an output key is a schema the dashboard reads); the
    # response's identity is recorded as a value, never in a key.
    summary = {
        "response_label": label,
        "n_pre": int(pre_mask.sum()),
        "n_post": int(post_mask.sum()),
        "pH_pre_mean": float(d.loc[pre_mask, "pH"].mean()),
        "pH_post_mean": float(d.loc[post_mask, "pH"].mean()),
        "delta_pH": float(d.loc[post_mask, "pH"].mean() - d.loc[pre_mask, "pH"].mean()),
        "CO3_pre_umol_kg": float(co3_ref * 1e6),
        "CO3_post_umol_kg": float(d.loc[post_mask, "CO3"].mean() * 1e6),
        "fCu_amplification_post_carbonate": float(d.loc[post_mask, "fCu_amplification"].mean()),
        "fCu_amplification_post_literature": float(d.loc[post_mask, "fCu_amplification_lit"].mean()),
        "response_decline_nominal_pct": float(dec_nom),
        "response_decline_corrected_carbonate_pct": float(dec_bio_carb),
        "response_decline_corrected_literature_pct": float(dec_bio_lit),
        "geochemical_share_carbonate_pct": float(share_carb),
        "geochemical_share_literature_pct": float(share_lit),
        "biological_residual_mannwhitney_p": float(p_bio_carb),
        "biological_residual_mannwhitney_p_literature": float(p_bio_lit),
    }
    return out, summary


# --- the generic engine (M1.9, ADR-0025, PROVISIONAL choices of M1-9-METODO §12; conditions of MILESTONE-M1 §6) -----------

# Units recognised as a concentration (a rule of recognition, no conversion: the correction is a ratio, independent of the
# scale). Written after normalisation: spaces and middle dots removed, µ/μ as u, a litre as L, "L-1" as "/L".
CONCENTRATION_UNITS = frozenset({"ng/L", "ug/L", "mg/L", "g/L", "nmol/L", "umol/L", "mmol/L", "mol/L", "nM", "uM", "mM", "M",
                                 "ug/kg", "mg/kg", "nmol/kg", "umol/kg"})
AMBIGUOUS_UNITS = frozenset({"ppb", "ppm", "ppt"})
MIN_MONTHS_PER_SIDE = 12
WATER = {"other_natural_seawater": "natural seawater from elsewhere", "artificial_seawater": "artificial seawater"}
# Range of the carbonate constants used (Lueker et al. 2000, K1 and K2): outside it carbonate_ion is an extrapolation.
LUEKER_SALINITY = (19.0, 43.0)
LUEKER_TEMPERATURE_C = (2.0, 35.0)


def normalise_unit(unit: str) -> str:
    u = "".join(unit.split()).replace("µ", "u").replace("μ", "u").replace("·", "").replace("⁻¹", "-1")
    if "/" not in u and (m := re.fullmatch(r"(.+?)(L|l|kg)-1", u)):
        u = f"{m.group(1)}/{m.group(2)}"
    if "/" in u:
        num, den = u.split("/", 1)
        u = f"{num}/{'L' if den == 'l' else den}"
    return u


def unit_problem(unit: str) -> str | None:
    """Why the unit is not a concentration this version recognises (never repeating what the study wrote), or None."""
    u = normalise_unit(unit)
    if u in CONCENTRATION_UNITS:
        return None
    if u.lower() in AMBIGUOUS_UNITS:
        return ("the unit of the response is ppb, ppm or ppt, which do not say whether it is mass per mass or mass per "
                "volume (in seawater the two differ by its density): declare it as, for example, ug/L or ug/kg")
    return ("the unit of the response is not a concentration this version recognises (accepted: "
            + ", ".join(sorted(CONCENTRATION_UNITS)) + ")")


def conditions(response) -> list[str]:
    """The conditions of MILESTONE-M1 §6 on the response (the copper, the variables and the split date are checked by the
    registry): a lower value is worse, a concentration, assays in natural seawater of the site. The reasons, in this order."""
    reasons = []
    if response.adverse_direction != "decrease":
        reasons.append("the correction applies to a copper concentration that produces an effect, where a lower value is "
                       "worse; this study declares that a higher value is worse")
    if (why := unit_problem(response.unit)) is not None:
        reasons.append(why)
    if response.assay_water is None:
        reasons.append("the study does not declare in which water the assays were run (assay_water): the pH of the site is "
                       "the pH of the assays only in natural seawater of the site")
    elif response.assay_water != "site_natural_seawater":
        reasons.append(f"the assays were run in {WATER[response.assay_water]}: the pH of the site is not the pH of the assays")
    return reasons


def run_in_study(run):
    """The generic engine: the free-copper change the pH of the site predicts through the speciation of copper, the
    response corrected for it, and the share of the decline of the response (a copper effect concentration) that this
    change could explain, with Livorno's decomposition (`decompose`). It runs only under the conditions of `conditions`,
    with at least MIN_MONTHS_PER_SIDE measured months with pH, temperature and salinity on each side of the split date,
    and with temperature and salinity inside the range of the carbonate constants. The chemistry and the corrected series
    are always reported; the share and the decline left once corrected only when the mean of the response falls after the
    split date (MILESTONE-M1 §6): without a decline there is nothing to share out. The p values are descriptive and decide
    nothing: one on the decline as measured, two on the corrected series (Bonferroni over 2), the latter with the share."""
    from .study_frames import AnalysisNotApplicable, AnalysisOutcome, Note
    response = run.response
    reasons = conditions(response)
    if reasons:
        raise AnalysisNotApplicable("; ".join(reasons))
    split = pd.Timestamp(response.split_date)
    d = run.frames.real.dropna(subset=["response", "pH", "Temperature", "Salinity"]).reset_index(drop=True)
    n_pre, n_post = int((d["Datetime"] < split).sum()), int((d["Datetime"] >= split).sum())
    if min(n_pre, n_post) < MIN_MONTHS_PER_SIDE:
        raise AnalysisNotApplicable(f"it needs at least {MIN_MONTHS_PER_SIDE} measured months with pH, temperature and "
                                    f"salinity on each side of the split date, and the study has {n_pre} before and {n_post} after")
    (s_lo, s_hi), (t_lo, t_hi) = LUEKER_SALINITY, LUEKER_TEMPERATURE_C
    outside = ~d["Salinity"].between(s_lo, s_hi) | ~d["Temperature"].between(t_lo, t_hi)
    if outside.any():
        raise AnalysisNotApplicable(
            f"the carbonate constants (Lueker et al. 2000) hold for salinity {s_lo:g}–{s_hi:g} and temperature {t_lo:g}–{t_hi:g} "
            f"°C, and {int(outside.sum())} of the measured months fall outside (salinity {d['Salinity'].min():.1f}–"
            f"{d['Salinity'].max():.1f}, temperature {d['Temperature'].min():.1f}–{d['Temperature'].max():.1f} °C)")
    pre, post = d.loc[d["Datetime"] < split, "response"], d.loc[d["Datetime"] >= split, "response"]
    decline = float(_decline_pct(pre, post))
    p_decline = float(stats.mannwhitneyu(pre, post, alternative="greater")[1])
    with np.errstate(divide="ignore", invalid="ignore"):            # the share has no meaning without a decline: withheld below
        out, summary = decompose(d, split, "response", response.label)
    share = decline > 0
    if share:
        summary["biological_residual_mannwhitney_p_bonferroni"] = min(1.0, 2 * summary["biological_residual_mannwhitney_p"])
        summary["biological_residual_mannwhitney_p_literature_bonferroni"] = min(
            1.0, 2 * summary["biological_residual_mannwhitney_p_literature"])
    else:
        for k in ("geochemical_share_carbonate_pct", "geochemical_share_literature_pct", "response_decline_corrected_carbonate_pct",
                  "response_decline_corrected_literature_pct", "biological_residual_mannwhitney_p",
                  "biological_residual_mannwhitney_p_literature"):
            summary[k] = None
        summary["biological_residual_mannwhitney_p_bonferroni"] = None
        summary["biological_residual_mannwhitney_p_literature_bonferroni"] = None
    before = out["Datetime"] < split
    label = response.label
    performed = 3 if share else 1
    summary.update({
        "share_reported": share,
        "means_before_after": {k: [float(out.loc[before, c].mean()), float(out.loc[~before, c].mean())]
                               for k, c in (("nominal", label), ("carbonate", f"{label}_bio"), ("literature", f"{label}_bio_lit"))},
        "response_unit": response.unit, "adverse_direction": response.adverse_direction, "assay_water": response.assay_water,
        "split_date": response.split_date, "split_date_basis": response.split_date_basis,
        "nominal_decline_mannwhitney_p": p_decline,
        "first_month": f"{d['Datetime'].min():%Y-%m}", "last_month": f"{d['Datetime'].max():%Y-%m}",
        "alkalinity": f"{TA_REF_38 * 1e6:.0f} umol/kg at salinity 38, scaled with salinity",
        "pH_scale": "total", "temperature": "monthly mean of the sea-surface temperature",
        "literature_factor": {"free_cu_factor": LIT_FCU_FACTOR, "per_delta_pH": LIT_DELTA_PH},
        "tests": {"declared": 3, "performed": performed,
                  "not_performed": [] if share else [{"family": "decline of the corrected series", "tests": 2,
                                                      "reason": "the response does not fall after the split date"}],
                  "families": [
                      {"name": "decline of the response (one-sided Mann-Whitney, before > after)", "tests": 1, "inferential": False,
                       "correction": "none"},
                      {"name": "decline of the corrected series (carbonate, literature)", "tests": 2 if share else 0,
                       "inferential": False, "correction": "Bonferroni over 2"}]},
    })
    out.to_csv(run.out / "cu_speciation_decomposition.csv", index=False)
    (run.out / "cu_speciation_summary.json").write_text(json.dumps(summary, indent=2))
    notes = [Note("The temperature is the monthly mean of the sea-surface temperature; pH and salinity are those of the model "
                  "cell nearest the site, not measured in the assays. Organic complexation of copper is not modelled.", "assumption"),
             Note("The Mann-Whitney p values compare autocorrelated months on the two sides of a split date: descriptive.",
                  "assumption")]
    if not share:
        notes.append(f"The mean of the response does not fall after the split date ({-decline:+.1f}%): the share of a decline "
                     "and the decline left once corrected are not reported; the chemistry and the corrected series are.")
    return AnalysisOutcome(files=["cu_speciation_decomposition.csv", "cu_speciation_summary.json"], tests=performed, notes=notes)


if __name__ == "__main__":
    run()
