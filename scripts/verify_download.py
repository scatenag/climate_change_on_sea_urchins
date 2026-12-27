"""Manual verification of ccsu-download-sst against the real Copernicus service (milestone M1.2).

Run by .github/workflows/verify_download.yml with the repository's Copernicus secrets in the environment
of this process; the script prints only its report, after the check (what the in-process download writes or logs is
discarded), and the outputs are checked not to contain the credentials: only then the
workflow publishes them (this script writes `publish=true` to the step's outputs; if it finds a credential, or stops
before the check, nothing is published).
Writes nothing in the repository: everything goes under the output directory given as the argument.

Three cases, with the outcomes the milestone expects:
  - Livorno: a series that equals data/sst_daily.csv on the days both have a value (max |diff| < 1e-4 degC);
  - Pisa, a land cell near the coast: refused as a land cell, the nearest sea cell about ten km away;
  - Anatolia, inland but inside the Mediterranean products' bounding box: refused with the message that does not choose
    between an inland point and a sea the product does not cover; if it returns data, that is a failure to report.
    (Until ADR-0026 this case was the Black Sea, which now takes the global product: it is one of the cases below.)
Three cases of the global products (ADR-0026), each a daily SST from 2020: the Black Sea (inside the Mediterranean box, a sea
those products do not model), the Atlantic off Lisbon, the Pacific off Monterey. Each must come from the global dataset that
catalog.source_for names for the point (the manifest says which), with values inside a plausible range in the unit of the
analyses (only a gross error fails: a unit left in kelvin or pascal, another variable); with the third argument, the five
monthly variables at the Atlantic point the same way.
More cases when a third argument is given (milestone M1.8): each monthly variable of the catalogue (temperature 0-10 m, pH,
salinity, oxygen, CO2),
downloaded for Livorno with `--variable`, against its column of data/env_copernicus.csv on the months both have, in two intervals
that pass or fail on their own: up to 2023-05 the values must be the file's (max |diff| below 1e-3), from 2023-06 only a gross
difference fails (a wide limit per variable: the file and today's product are known to differ there). In either interval fewer
than 12 common months fail; the months that differ by more than 1e-4 are counted and reported.
For each monthly variable it also reports, without limits, how the file and today's product differ from 2023-06 to 2026-01,
and from 2026-02 (the months written by scripts/fetch_copernicus_update.py) how that script's mean differs from the package's
on the same grid, downloaded a second time for those months only, and how the file differs from each (months.csv has the values).
Today's product is the multiyear one; the months the update job took from the analysis-forecast product are on a row of their own,
and the months of the file that today's product does not have are listed. A grid that lacks months of the downloaded series fails.
usage: verify_download.py <output dir> [path to data/sst_daily.csv [path to data/env_copernicus.csv]]
"""
import contextlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from climate_change_on_sea_urchins import catalog, download

sys.path.insert(0, str(Path(__file__).resolve().parent))
import publish_check  # noqa: E402  (a script next to this one)

CASES = [
    dict(name="livorno", label="Livorno", lat=43.4278, lon=10.3956, start="2003-01-01"),
    dict(name="pisa", label="Pisa", lat=43.72, lon=10.45, start="2020-01-01"),
    dict(name="anatolia", label="Anatolia", lat=39.0, lon=33.0, start="2020-01-01"),
]
# The global products (ADR-0026): points the Mediterranean products do not serve.
ATLANTIC, PACIFIC = (38.5, -9.6), (36.6, -122.2)          # off Lisbon, off Monterey: open sea at every grid of the products
GLOBAL_CASES = [
    dict(name="mar_nero", label="Mar Nero", lat=43.0, lon=31.0, start="2020-01-01", variable="sst_daily"),
    dict(name="atlantico", label="Atlantico", lat=ATLANTIC[0], lon=ATLANTIC[1], start="2020-01-01", variable="sst_daily"),
    dict(name="pacifico", label="Pacifico", lat=PACIFIC[0], lon=PACIFIC[1], start="2020-01-01", variable="sst_daily"),
]
# Plausible values at those points, in the unit of the analyses: wide, they only stop a gross error (a unit left in kelvin or
# pascal, another variable). PROVISIONAL (ADR-0026).
PLAUSIBLE = {"sst_daily": (-2.0, 35.0), "temperature_monthly": (-2.0, 35.0), "salinity_monthly": (30.0, 40.0),
             "ph_monthly": (7.7, 8.4), "o2_monthly": (150.0, 400.0), "co2_monthly": (200.0, 600.0)}
MIN_VALUES = {"P1D": 365, "P1M": 12}
MAX_DIFF = 1e-4
MIN_COMMON_MONTHS = 12
PISA_KM = (5, 25)
# data/env_copernicus.csv against today's product (ADR-0021): measured by the owner on the real service, the five variables are the
# file's up to May 2023 (median |diff| about 1e-5) and differ from June 2023 (up to 4.6 for the oxygen, 20.3 for the CO2).
SPLIT_MONTH = "2023-06-01"
MAX_DIFF_UNTIL_SPLIT = 1e-3
INTERVALS = (("until_2023_05", "until 2023-05"), ("from_2023_06", "from 2023-06"))
# The wide limit is the largest |month-to-month change| of the file (temperature 5.58, pH 0.0751, salinity 0.7401, oxygen 22.99, CO2 99.58, measured
# 2026-11-28): it only stops a gross error (a unit, another variable). PROVISIONAL (ADR-0021).
MONTHLY_CASES = {
    # the catalogue names the 0-10 m temperature apart from the daily SST; the file calls it Temperature
    "temperature": dict(name="temperature_livorno", label="Livorno", lat=43.4278, lon=10.3956, start="2003-01-01",
                        variable="temperature_monthly", column="Temperature_0_10m", reference_column="Temperature", max_diff_after=5.6),
    "ph": dict(name="ph_livorno", label="Livorno", lat=43.4278, lon=10.3956, start="2003-01-01", variable="ph_monthly", column="pH",
               max_diff_after=0.075),
    "salinity": dict(name="salinity_livorno", label="Livorno", lat=43.4278, lon=10.3956, start="2003-01-01", variable="salinity_monthly",
                     column="Salinity", max_diff_after=0.74),
    "o2": dict(name="o2_livorno", label="Livorno", lat=43.4278, lon=10.3956, start="2003-01-01", variable="o2_monthly", column="O2",
               max_diff_after=23.0),
    "co2": dict(name="co2_livorno", label="Livorno", lat=43.4278, lon=10.3956, start="2003-01-01", variable="co2_monthly", column="CO2",
                max_diff_after=100.0),
}

# with the third argument, each monthly variable at the Atlantic point, from its global product (ADR-0026)
GLOBAL_MONTHLY_CASES = [dict(name=f"{key}_atlantico", label="Atlantico", lat=ATLANTIC[0], lon=ATLANTIC[1], start="2020-01-01",
                             variable=case["variable"]) for key, case in MONTHLY_CASES.items()]


# the first month of data/env_copernicus.csv written by scripts/fetch_copernicus_update.py; the earlier ones come from one
# download of the whole period (2026-03-11)
UPDATE_FROM = "2026-02-01"
BBOX_DELTA = 0.1       # as ccsu-download-sst's default and config.BBOX_DELTA
# The months of the file from UPDATE_FROM that the update job took from the analysis-forecast product, as its logs say (read
# 2026-11-28): 2026-09 of oxygen, pH and CO2 (run 42042082130 of 2026-11-05); 2026-07 and 08 came from the multiyear product
# (runs 33959670044, 37319831363); the logs of the run that wrote 2026-02 to 06 have expired. Later months: not known here.
ANFC_MONTHS = {"o2": ("2026-09-01",), "ph": ("2026-09-01",), "co2": ("2026-09-01",)}


def interval_limit(case: dict, interval: str) -> float:
    return MAX_DIFF_UNTIL_SPLIT if interval == "until_2023_05" else case["max_diff_after"]


def compare_series(downloaded: Path, reference: Path, column: str = "Temperature", since: str | None = None,
                   before: str | None = None, reference_column: str | None = None) -> dict:
    """Days (or months) with a value in both series, and the largest absolute difference on them; `since` (included) and
    `before` (excluded) keep only that part of the common dates; `reference_column` when the reference names the value
    differently."""
    a = pd.read_csv(downloaded, parse_dates=["Datetime"]).set_index("Datetime")[column]
    b = pd.read_csv(reference, parse_dates=["Datetime"]).set_index("Datetime")[reference_column or column]
    both = a.dropna().index.intersection(b.dropna().index)
    if since:
        both = both[both >= pd.Timestamp(since)]
    if before:
        both = both[both < pd.Timestamp(before)]
    return {"common_days": int(len(both)), "max_abs_diff": float((a[both] - b[both]).abs().max()) if len(both) else None,
            "over_1e-4": int(((a[both] - b[both]).abs() > 1e-4).sum()),
            "downloaded_days": int(a.notna().sum()), "reference_days": int(b.notna().sum()),
            "downloaded_end": a.dropna().index.max().date().isoformat()}


def compare_intervals(downloaded: Path, reference: Path, column: str, reference_column: str | None = None) -> dict:
    """The comparison of a monthly variable, one for each interval of INTERVALS."""
    return {"until_2023_05": compare_series(downloaded, reference, column, before=SPLIT_MONTH, reference_column=reference_column),
            "from_2023_06": compare_series(downloaded, reference, column, since=SPLIT_MONTH, reference_column=reference_column)}


def reduce_both(cube, factor: float, offset: float = 0.0) -> pd.DataFrame:
    """Two means of one grid (time, depth, latitude, longitude): `grid_at_once` as the package and the full script (the sea cells
    at each depth, then the depths); `grid_one_dim` as scripts/fetch_copernicus_update.py (depth, then latitude, then longitude,
    each over the values left by the one before). Both converted as the package converts (`download._converted`)."""
    v = cube.values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # land cells are all-NaN slices
        at_once = np.nanmean(np.nanmean(v, axis=(2, 3)), axis=1)
        one_dim = np.nanmean(np.nanmean(np.nanmean(v, axis=1), axis=1), axis=1)
    index = pd.DatetimeIndex(cube.times.astype("datetime64[M]").astype("datetime64[ns]"))
    return pd.DataFrame({"grid_at_once": download._converted(at_once, factor, offset),
                         "grid_one_dim": download._converted(one_dim, factor, offset)}, index=index)


def months_table(case: dict, downloaded: Path, reference: Path) -> pd.DataFrame:
    """The months from SPLIT_MONTH: the file's value and today's series as downloaded."""
    def series(path, column):
        return pd.read_csv(path, parse_dates=["Datetime"]).set_index("Datetime")[column]
    table = pd.DataFrame({"file": series(reference, case.get("reference_column") or case["column"]),
                          "today_at_once": series(downloaded, case["column"])})
    table = table[table.index >= pd.Timestamp(SPLIT_MONTH)].sort_index()
    table.index.name = "Datetime"
    return table


@contextlib.contextmanager
def quiet():
    """Nothing printed or logged while inside: what the toolbox writes in this process would go to the job's log unchecked."""
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            yield
    finally:
        logging.disable(previous)


def grid_means(case: dict, client, credentials, end: str) -> tuple[pd.DataFrame, str | None]:
    """The two means of today's grid from UPDATE_FROM up to `end`, and the version of the dataset. Errors of the client come
    out as DownloadError with the credentials masked."""
    grid = pd.DataFrame(columns=["grid_at_once", "grid_one_dim"], dtype=float)
    first, last = pd.Timestamp(UPDATE_FROM).date(), pd.Timestamp(end).date()
    variable = catalog.get(case["variable"])

    def read():
        version = client.coverage_of(variable).version
        if last < first:
            return None, version
        return client.subset(variable, lat_min=case["lat"] - BBOX_DELTA, lat_max=case["lat"] + BBOX_DELTA,
                             lon_min=case["lon"] - BBOX_DELTA, lon_max=case["lon"] + BBOX_DELTA, start=first, end=last,
                             credentials=credentials, dataset_version=version), version
    with quiet():
        cube, version = download._call(read, credentials, "downloading the grid")
    if cube is not None:
        grid = reduce_both(cube, *download._factors(variable))
    return grid, version


def difference_rows(table: pd.DataFrame, anfc_months: tuple = ()) -> list[dict]:
    """The differences of the table of the months, on the months that have both values: how many, the largest, the mean with its
    sign and the mean of the absolute values. The file's months taken from the analysis-forecast product are compared apart;
    the two means and the check, computed on today's grid alone, use every month."""
    old, new = table[table.index < pd.Timestamp(UPDATE_FROM)], table[table.index >= pd.Timestamp(UPDATE_FROM)]
    apart = new.index.isin(pd.to_datetime(list(anfc_months)))
    kept, own = new[~apart], new[apart]
    before, after = "2023-06 to 2026-01", "from 2026-02"
    pairs = [(before, "file - today, mean at once", old["file"] - old["today_at_once"]),
             (after, "today: update-script mean - mean at once", new["grid_one_dim"] - new["grid_at_once"]),
             (after, "file - today, update-script mean", kept["file"] - kept["grid_one_dim"]),
             (after, "file - today, mean at once", kept["file"] - kept["grid_at_once"])]
    if anfc_months:
        pairs.append((after, "file (analysis-forecast months) - today, update-script mean", own["file"] - own["grid_one_dim"]))
    pairs.append((after, "check: grid mean at once - downloaded series", new["grid_at_once"] - new["today_at_once"]))
    rows = []
    for period, what, diff in pairs:
        d = diff.dropna().astype(float)
        rows.append({"period": period, "what": what, "n": int(len(d)),
                     "max_abs": float(d.abs().max()) if len(d) else None, "mean": float(d.mean()) if len(d) else None,
                     "mean_abs": float(d.abs().mean()) if len(d) else None})
    return rows


def two_means_summary(report: dict, about: dict) -> list[str]:
    if not report:
        return []
    lines = ["", "## `data/env_copernicus.csv`, today's product and the two means", "",
             "- **mean at once**: the sea cells of the box at each depth, then the depths (`scripts/fetch_copernicus.py` and the package).",
             "- **update-script mean**: depth, then latitude, then longitude, one at a time (`scripts/fetch_copernicus_update.py`).",
             "- Differences are in the variable's unit. The `from 2023-06` row of the tables above also covers the months written by "
             "the update script.",
             "- The file's months from 2026-02 were taken from the multiyear or the analysis-forecast product; for 2026-02 to 06 "
             "the job's logs have expired."]
    for key, rows in report.items():
        a = about[key]
        version = f"version `{a['version']}`" if a["version"] else "version not read"
        lines += ["", f"### {MONTHLY_CASES[key]['column']}: file, today's product and the two means", "",
                  f"- today: `{a['dataset']}` {version} (multiyear only), last month {a['last_month']}; unit {a['unit']}; "
                  f"copernicusmarine {a['toolbox']}",
                  f"- months of the file from 2026-02 not compared (no value today): {', '.join(a['not_compared']) or 'none'}"]
        if key in ANFC_MONTHS:
            lines.append("- months the update job took from the analysis-forecast product (its logs): "
                         + ", ".join(m[:7] for m in ANFC_MONTHS[key]))
        lines += ["", "| Months | Difference | Months compared | Max abs | Mean | Mean abs |", "|---|---|---|---|---|---|"]
        for r in rows:
            values = " | ".join("-" if r[k] is None else f"{r[k]:.4g}" for k in ("max_abs", "mean", "mean_abs"))
            lines.append(f"| {r['period']} | {r['what']} | {r['n']} | {values} |")
    return lines


def nearest_sea_km(message: str):
    m = re.search(r"about (\d+) km away", message)
    return int(m.group(1)) if m else None


def run_case(case: dict, out: Path) -> dict:
    folder = out / case["name"]
    folder.mkdir(parents=True, exist_ok=True)
    exe = shutil.which("ccsu-download-sst") or "ccsu-download-sst"
    cmd = [exe, "--lat", str(case["lat"]), "--lon", str(case["lon"]), "--name", case["label"],
           "--start", case["start"], "--out", str(folder)]
    if case.get("variable"):
        cmd += ["--variable", case["variable"]]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
    seconds = time.perf_counter() - t0
    (folder / "stdout.txt").write_text(r.stdout)
    (folder / "stderr.txt").write_text(r.stderr)
    return {"returncode": r.returncode, "seconds": round(seconds, 1), "stdout": r.stdout, "stderr": r.stderr}


def check(results: dict, livorno_cmp: dict | None) -> list[str]:
    """The expectations of the milestone; the list of those not met."""
    failures = []
    L = results["livorno"]
    if L["returncode"] != 0:
        failures.append(f"Livorno: download failed ({L['stderr'].strip()[:300]})")
    elif not livorno_cmp or not livorno_cmp["common_days"]:
        failures.append("Livorno: no common days with data/sst_daily.csv")
    elif livorno_cmp["max_abs_diff"] >= MAX_DIFF:
        failures.append(f"Livorno: max |diff| {livorno_cmp['max_abs_diff']:.3g} is not below {MAX_DIFF}")
    P = results["pisa"]
    km = nearest_sea_km(P["stderr"])
    if P["returncode"] == 0:
        failures.append("Pisa: returned data instead of being refused")
    elif "land in the product" not in P["stderr"]:
        failures.append(f"Pisa: refused, but not as a land cell ({P['stderr'].strip()[:300]})")
    elif km is None or not PISA_KM[0] <= km <= PISA_KM[1]:
        failures.append(f"Pisa: nearest sea cell at {km} km, expected about ten (between {PISA_KM[0]} and {PISA_KM[1]})")
    B = results["anatolia"]
    if B["returncode"] == 0:
        failures.append("Anatolia: RETURNED DATA instead of being refused")
    elif "inland, or in a sea the product does not cover" not in B["stderr"]:
        failures.append(f"Anatolia: refused, but with another message ({B['stderr'].strip()[:300]})")
    return failures


def check_global(case: dict, result: dict, out: Path) -> tuple[list[str], dict | None]:
    """A case of the global products (ADR-0026): the failures, and what was downloaded (dataset, product, values). It must have
    come from the global dataset catalog.source_for names for the point, with enough values, all inside the plausible range."""
    what = f"{case['label']} ({case['variable']})"
    if result["returncode"] != 0:
        return [f"{what}: download failed ({result['stderr'].strip()[:300]})"], None
    entry = catalog.get(case["variable"])
    expected = catalog.source_for(entry, case["lat"], case["lon"])
    csv_name, manifest_name = download.series_files(case["variable"])
    folder = out / case["name"]
    manifest = json.loads((folder / manifest_name).read_text())
    values = pd.read_csv(folder / csv_name)[entry.column]
    low, high = PLAUSIBLE[case["variable"]]
    stats = {"dataset": manifest["dataset"]["id"], "product": manifest["product"]["id"], "with_value": int(values.notna().sum()),
             "missing": int(values.isna().sum()), "min": float(values.min()) if values.notna().any() else None,
             "max": float(values.max()) if values.notna().any() else None, "plausible": [low, high]}
    failures = []
    if expected is entry or stats["dataset"] != expected.dataset_multiyear:
        failures.append(f"{what}: downloaded from {stats['dataset']}, not from the global dataset {expected.dataset_multiyear}")
    if stats["with_value"] < MIN_VALUES[entry.cadence]:
        failures.append(f"{what}: only {stats['with_value']} values (at least {MIN_VALUES[entry.cadence]})")
    elif not (low <= stats["min"] and stats["max"] <= high):
        failures.append(f"{what}: values from {stats['min']:.4g} to {stats['max']:.4g}, outside the plausible {low} to {high} "
                        f"{entry.unit_analysis}")
    return failures, stats


def check_monthly(case: dict, result: dict, cmp: dict | None) -> list[str]:
    """A monthly variable of Livorno against data/env_copernicus.csv, interval by interval: the failures (a download that
    failed or gave no series; in an interval, too few common months or a difference not below its limit)."""
    col = case["column"]
    if result["returncode"] != 0:
        return [f"{col}: download failed ({result['stderr'].strip()[:300]})"]
    if cmp is None:
        return [f"{col}: no series to compare with data/env_copernicus.csv"]
    failures = []
    for interval, label in INTERVALS:
        part, limit = cmp[interval], interval_limit(case, interval)
        if part["common_days"] < MIN_COMMON_MONTHS:
            failures.append(f"{col}, {label}: only {part['common_days']} common months with data/env_copernicus.csv "
                            f"(at least {MIN_COMMON_MONTHS})")
        elif part["max_abs_diff"] >= limit:
            failures.append(f"{col}, {label}: max |diff| {part['max_abs_diff']:.3g} is not below {limit}")
    return failures


def summary(results: dict, livorno_cmp, failures: list[str], monthly: dict | None = None,
            two_means: dict | None = None, about: dict | None = None, global_stats: dict | None = None) -> str:
    L, P, B = results["livorno"], results["pisa"], results["anatolia"]
    lines = ["## Download check (M1.2)", "", "| Case | Exit | Seconds |", "|---|---|---|"]
    for k, label in (("livorno", "Livorno"), ("pisa", "Pisa"), ("anatolia", "Anatolia")):
        lines.append(f"| {label} | {results[k]['returncode']} | {results[k]['seconds']} |")
    lines += ["", "### Livorno against `data/sst_daily.csv`"]
    if livorno_cmp:
        lines += [f"- common days (value in both): **{livorno_cmp['common_days']}**",
                  f"- max |diff|: **{livorno_cmp['max_abs_diff']}** degC (limit {MAX_DIFF})",
                  f"- days with a value: downloaded {livorno_cmp['downloaded_days']}, reference {livorno_cmp['reference_days']}; "
                  f"downloaded series ends {livorno_cmp['downloaded_end']}",
                  f"- download time: **{L['seconds']} s**"]
    else:
        lines.append("- no comparison (download failed)")
    for key, cmp in (monthly or {}).items():
        case = MONTHLY_CASES[key]
        if cmp is None:
            lines += ["", f"### Monthly {case['column']} of Livorno (M1.8)", "- no comparison (download failed)"]
            continue
        lines += ["", f"### Monthly {case['column']} of Livorno against `data/env_copernicus.csv` (M1.8)", "",
                  "| Months | Common | Max abs diff | Limit | Differ by more than 1e-4 |", "|---|---|---|---|---|"]
        for interval, label in INTERVALS:
            part = cmp[interval]
            lines.append(f"| {label} | {part['common_days']} | {part['max_abs_diff']} | {interval_limit(case, interval)} "
                         f"| {part['over_1e-4']} |")
        whole = cmp["until_2023_05"]      # what was downloaded is the same in both parts
        lines += ["", f"- downloaded {whole['downloaded_days']} months, reference {whole['reference_days']}; "
                      f"downloaded series ends {whole['downloaded_end']}",
                  f"- download time: **{results[key]['seconds']} s**"]
    lines += two_means_summary(two_means or {}, about or {})
    if global_stats:
        lines += ["", "### Global products (ADR-0026)", "",
                  "| Case | Variable | Exit | Seconds | Dataset | Product | With a value | Missing | Min | Max | Plausible |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for case in GLOBAL_CASES + GLOBAL_MONTHLY_CASES:
            if case["name"] not in global_stats:
                continue
            st, r = global_stats[case["name"]], results[case["name"]]
            cells = (["-"] * 7 if st is None else
                     [f"`{st['dataset']}`", st["product"], str(st["with_value"]), str(st["missing"]),
                      "-" if st["min"] is None else f"{st['min']:.4g}", "-" if st["max"] is None else f"{st['max']:.4g}",
                      f"{st['plausible'][0]} to {st['plausible'][1]}"])
            lines.append(f"| {case['label']} ({case['lat']}, {case['lon']}) | {case['variable']} | {r['returncode']} | {r['seconds']} | "
                         + " | ".join(cells) + " |")
    lines += ["", "### Pisa (43.72, 10.45)", "```", (P["stderr"] or P["stdout"]).strip(), "```",
              "", "### Anatolia (39.0, 33.0)", "```", (B["stderr"] or B["stdout"]).strip(), "```", "",
              "### Outcome", ""]
    lines += [f"- FAIL: {f}" for f in failures] if failures else ["- every case as expected"]
    return "\n".join(lines) + "\n"


def main(argv=None, client=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    out = Path(argv[0])
    reference = Path(argv[1]) if len(argv) > 1 else Path("data/sst_daily.csv")
    monthly_reference = Path(argv[2]) if len(argv) > 2 else None
    out.mkdir(parents=True, exist_ok=True)
    results = {c["name"]: run_case(c, out) for c in CASES}
    global_cases = GLOBAL_CASES + (GLOBAL_MONTHLY_CASES if monthly_reference is not None else [])
    results.update({c["name"]: run_case(c, out) for c in global_cases})
    monthly = {}
    if monthly_reference is not None:
        for key, case in MONTHLY_CASES.items():
            results[key] = run_case(case, out)
            csv = out / case["name"] / f"{case['variable']}.csv"
            monthly[key] = (compare_intervals(csv, monthly_reference, case["column"], case.get("reference_column"))
                            if results[key]["returncode"] == 0 and csv.exists() else None)
    livorno_cmp = None
    csv = out / "livorno" / "sst_daily.csv"
    if results["livorno"]["returncode"] == 0 and csv.exists():
        livorno_cmp = compare_series(csv, reference)
    failures = check(results, livorno_cmp)
    global_stats = {}
    for case in global_cases:
        found, global_stats[case["name"]] = check_global(case, results[case["name"]], out)
        failures += found
    for key, case in MONTHLY_CASES.items():
        if key in monthly:
            failures += check_monthly(case, results[key], monthly[key])
    credentials = download.Credentials(os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME"),
                                       os.environ.get("COPERNICUSMARINE_SERVICE_PASSWORD"))
    two_means, about = {}, {}
    for key, case in MONTHLY_CASES.items():
        if monthly.get(key) is None:
            continue
        folder, variable = out / case["name"], catalog.get(case["variable"])
        end = monthly[key]["from_2023_06"]["downloaded_end"]
        table = months_table(case, folder / f"{case['variable']}.csv", monthly_reference)
        new = table[table.index >= pd.Timestamp(UPDATE_FROM)]
        about[key] = {"dataset": variable.dataset_multiyear, "version": None, "last_month": end[:7], "unit": variable.unit_analysis,
                      "toolbox": "unknown",
                      "not_compared": [m.strftime("%Y-%m") for m in new.index[new["file"].notna() & new["today_at_once"].isna()]]}
        try:
            with quiet():
                client = client or download.CopernicusClient()
            about[key]["toolbox"] = getattr(client, "versions", lambda: {})().get("copernicusmarine", "unknown")
            grid, about[key]["version"] = grid_means(case, client, credentials, end)
        except download.DownloadError as e:
            failures.append(f"{case['column']}: the two means from {UPDATE_FROM[:7]} could not be computed ({str(e)[:300]})")
            table = table.assign(grid_at_once=np.nan, grid_one_dim=np.nan)
        else:
            table = table.join(grid, how="left")
            expected = int(new["today_at_once"].notna().sum())
            got = int((table.loc[new.index, "grid_at_once"].notna() & new["today_at_once"].notna()).sum())
            if got != expected:
                failures.append(f"{case['column']}: the grid gives {got} of the {expected} months from {UPDATE_FROM[:7]}")
        table.to_csv(folder / "months.csv")
        two_means[key] = difference_rows(table, ANFC_MONTHS.get(key, ()))
        off = two_means[key][-1]["max_abs"]
        if off is not None and off >= MAX_DIFF:
            failures.append(f"{case['column']}: the grid does not give the downloaded series (max |diff| {off:.3g})")
    text = summary(results, livorno_cmp, failures, monthly, two_means, about, global_stats)
    (out / "summary.md").write_text(text)
    (out / "summary.json").write_text(json.dumps(
        {"livorno": livorno_cmp, "monthly": monthly, "two_means": two_means, "two_means_about": about, "seconds": {k: v["seconds"] for k, v in results.items()},
         "pisa_message": results["pisa"]["stderr"].strip(), "anatolia_message": results["anatolia"]["stderr"].strip(),
         "global": global_stats,
         "failures": failures}, indent=2))
    # The credentials must not be anywhere in the outputs: nothing leaves the runner before this check.
    if not publish_check.allow_publication([out], [credentials.username, credentials.password]):
        return 2
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(text)
    print(text)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
