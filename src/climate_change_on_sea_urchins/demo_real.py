"""The demo on real environmental data: "Try it with real environmental data (Livorno, Copernicus Marine)" (ADR-0025, the step on
the experience of use).

Step 1 is filled with no download and no credentials from a copy of the real environment of the Livorno site shipped with the
package (`example_data/livorno_environment/`): the daily sea-surface temperature and the monthly file of the repository's data,
byte for byte, at the commit `provenance.json` records, with the site and the baseline of the case's study file
(`scripts/copy_demo_environment.py` makes it; a test keeps it equal to the recorded checksums). The app never reads data/: it
reads this copy, as package data.

What the copy is. The series were made by the repository's scripts (`scripts/fetch_copernicus_daily.py`, `fetch_copernicus.py`,
`fetch_copernicus_update.py`) from the Mediterranean products of the catalogue, as the mean over the sea cells of the box of the
study around the site; they are not a download of the app, and the copy records neither the dataset version nor the grid cells
used. Its known issues (#84, #85, and #41 for the daily temperature) are said wherever the data are shown and travel in every
manifest. The response is the user's choice in step 2 (their file, or the test series built on this real temperature): the
response measured at the site, the case of the sea urchins, is not shipped here.

The series are written with the same files as a download (`download.write_result`), so step 2 and `ccsu-run-study` read them as
they read a download; every manifest carries a `copy` record, and the run copies the manifests into `run.json`."""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import pandas as pd
import yaml

from . import catalog, demo, download

COPY = resources.files("climate_change_on_sea_urchins") / "example_data" / "livorno_environment"
SST_FILE, MONTHLY_FILE = "sst_daily.csv", "env_copernicus.csv"
# The column of the monthly file that holds each monthly variable of the catalogue (the names scripts/fetch_copernicus_update.py
# writes; a test keeps them equal, through the dataset of each).
SOURCE_COLUMNS = {"temperature_monthly": "Temperature", "ph_monthly": "pH", "salinity_monthly": "Salinity", "o2_monthly": "O2",
                  "co2_monthly": "CO2"}

BUTTON = "🌊 Try it with real environmental data (Livorno, Copernicus Marine)"
LABEL = "Demo (real environment, Livorno)"
HOW = "from a copy of real Copernicus Marine data shipped with the app (no download)"
CREDIT = "Contains modified E.U. Copernicus Marine Service Information"
BOX_REASON = "the box the repository's scripts request around the site (bbox_delta of the case's study file)"
NOT_SHIPPED = ("The response measured at this site (the sea-urchin case) is not shipped with this demo: the response is yours in "
               "step 2, your own file or a test series.")

# The known issues of the copy, as the issues of the repository describe them.
ISSUE_85 = ("From 2023-06 the monthly values of the copy differ from those the Copernicus Marine service gives today for the same "
            "box and depths (oxygen by up to 4.6 mmol m-3 and CO₂ by up to 20.3 µatm, measured on 2026-11-27); the cause is not "
            "verified (issue #85).")
ISSUE_84 = ("From 2026-02 the months were added by the monthly update script, which averages one dimension at a time (depth, then "
            "latitude, then longitude) instead of over the sea cells as for the earlier months: those months are computed "
            "differently (issue #84). They may also come from the analysis-forecast continuation of a product where its multiyear "
            "series had not reached them; the copy does not record which.")
ISSUE_41 = ("The script that made the daily temperature fills a missing day by interpolation and does not record whether it did "
            "(issue #41).")


def provenance() -> dict:
    """What `scripts/copy_demo_environment.py` recorded: the date of the copy, the site and baseline of the case's study file, and
    for each file the file of data/ it comes from, that commit and its date, the scripts that made it, and its sha256."""
    return json.loads((COPY / "provenance.json").read_text())


def known_issues(catalog_id: str) -> list[str]:
    return [ISSUE_41] if catalog_id == "sst_daily" else [ISSUE_85, ISSUE_84]


def _all_issues() -> list[str]:
    return [ISSUE_85, ISSUE_84, ISSUE_41]


def _read(name: str) -> pd.DataFrame:
    with (COPY / name).open("rb") as f:
        return pd.read_csv(f, parse_dates=["Datetime"])


def _manifest(catalog_id: str, kind: str, prov: dict, file_name: str, column: str, series: pd.DataFrame) -> dict:
    v = catalog.get(catalog_id)
    period = {"start": series["Datetime"].min().date().isoformat(), "end": series["Datetime"].max().date().isoformat()}
    return {"format": 1, "kind": kind, "catalog_id": catalog_id,
            "copy": {"note": "A copy of real data shipped with the app, made by the repository's scripts: not a download of the "
                             "app. The dataset version and the grid cells used are not recorded.",
                     "taken_on": prov["taken_on"], "file": {"name": file_name, **prov["files"][file_name]}, "column": column,
                     "known_issues": known_issues(catalog_id), "credit": CREDIT},
            "dataset": {"id": v.dataset_multiyear, "version": "not recorded in the copy", "variable": v.variable,
                        "depth_m": [v.depth_min_m, v.depth_max_m]},
            "product": {"id": v.product, "resolution": v.resolution, "unit_native": v.unit_native, "kind": v.kind,
                        "description": v.description},
            "site": dict(prov["site"]),
            "period": {"requested": dict(period), "obtained": dict(period)},
            "conversion": download._conversion_record(v),
            "box_half_width_deg": prov["site"]["bbox_delta"], "box_reason": BOX_REASON,
            "versions": {"climate_change_on_sea_urchins": download._package_version()}}


def environment() -> dict[str, download.Result]:
    """The copy, by catalogue id: the daily temperature (`sst_daily`), then every monthly variable of the catalogue, each a
    `download.Result` with the columns of the catalogue, the values of the copy unchanged (a missing one stays missing) and a
    manifest with its `copy` record."""
    prov = provenance()
    sst = _read(SST_FILE).rename(columns={"Temperature": catalog.get("sst_daily").column})
    m = _manifest("sst_daily", "daily_sst", prov, SST_FILE, "Temperature", sst)
    missing = [d.date().isoformat() for d in sst.loc[sst.iloc[:, 1].isna(), "Datetime"]]
    m.update(n_days=int(len(sst)), missing_days={"count": len(missing), "days": missing, "truncated": False})
    out = {"sst_daily": download.Result(series=sst, manifest=m)}
    monthly = _read(MONTHLY_FILE)
    for catalog_id in catalog.monthly_ids():
        column = SOURCE_COLUMNS[catalog_id]
        series = pd.DataFrame({"Datetime": monthly["Datetime"], catalog.get(catalog_id).column: monthly[column]})
        mm = _manifest(catalog_id, "monthly_variable", prov, MONTHLY_FILE, column, series)
        gaps = [d.strftime("%Y-%m") for d in series.loc[series.iloc[:, 1].isna(), "Datetime"]]
        mm.update(n_months=int(len(series)), missing_months={"count": len(gaps), "months": gaps, "truncated": False})
        out[catalog_id] = download.Result(series=series, manifest=mm)
    return out


# ── what is said ─────────────────────────────────────────────────────────────────────────────────

def banner() -> str:
    p = provenance()
    s, dates = p["site"], sorted({f["commit_date"] for f in p["files"].values()})
    return (f"**Demo with real environmental data.** The sea temperature and the monthly variables on this page are a copy of "
            f"Copernicus Marine data for the site {s['name']} (off Livorno, latitude {s['lat']}, longitude {s['lon']}), shipped "
            f"with the app: copied on {p['taken_on']} from the data of the repository (last updated {', '.join(dates)}). Nothing "
            f"is downloaded and no account is needed. The response is your choice in step 2: your own file, or a test series. "
            f"{CREDIT}.")


def study_note() -> str:
    p = provenance()
    return (f"The environment is a copy of real Copernicus Marine data for the site {p['site']['name']} (off Livorno), shipped "
            f"with the app and copied on {p['taken_on']}, with known issues (#84, #85, #41). {CREDIT}.")


def results_banner(copy: dict | None = None) -> str:
    taken_on = (copy or {}).get("taken_on") or provenance()["taken_on"]
    return (f"**The environment of these results is real data**: a copy of Copernicus Marine data off Livorno shipped with the "
            f"app (copied on {taken_on}), with the known issues said in the Data section (#84, #85, #41). The response is the "
            "one of step 2.")


def copy_note() -> str:
    p = provenance()
    files = "; ".join(f"{name} from {f['from']} at commit {f['commit'][:7]} ({f['commit_date']}), made by "
                      f"{', '.join(f['made_by'])}" for name, f in p["files"].items())
    return (f"These environmental series are a copy of real data shipped with the app ({CREDIT}), copied on {p['taken_on']}: "
            f"{files}. The dataset version and the grid cells used are not recorded in the copy. Known issues: "
            + " ".join(_all_issues()))


# ── the step ─────────────────────────────────────────────────────────────────────────────────────

def start(ctx) -> None:
    """Step 1 done with the copy (no download, no credentials): its files go where a download's go, and the step's record says
    `copy`. Whatever the session had made before goes, as for a new download."""
    from . import step_site      # here, not at the top: step_site imports this module
    demo.clear(ctx)
    prov = provenance()
    results = environment()
    paths = {i: download.write_result(r, ctx.workdir / "inputs")["csv"] for i, r in results.items()}
    box = [prov["site"]["bbox_delta"], BOX_REASON]

    def record(r) -> dict:
        m = r.manifest
        return {"dataset": m["dataset"]["id"], "product": dict(m["product"]), "box": list(box),
                "start": m["period"]["obtained"]["start"], "end": m["period"]["obtained"]["end"], "seconds": None}

    variables = {i: {"label": catalog.get(i).label, "column": catalog.get(i).column, **record(r), "n_months": r.manifest["n_months"],
                     "missing_months": r.manifest["missing_months"]["count"], "csv": str(paths[i]), "note": None}
                 for i, r in results.items() if i != step_site.CATALOG_ID}
    m = results[step_site.CATALOG_ID].manifest
    ctx.data["step1"] = {"inputs_key": ("demo-real", prov["taken_on"]), "site": dict(m["site"]), "baseline": tuple(prov["baseline"]),
                         "start_note": None, **record(results[step_site.CATALOG_ID]), "n_days": m["n_days"],
                         "missing_days": m["missing_days"]["count"], "csv": str(paths[step_site.CATALOG_ID]),
                         "variables": variables, "copy": {"taken_on": prov["taken_on"]}}
    ctx.data["step1_view"] = step_site.build_view(paths[step_site.CATALOG_ID], tuple(prov["baseline"]))
    ctx.label = LABEL


def is_real(ctx) -> bool:
    """Whether the session's step 1 is this demo (not a download, not the synthetic demo, not nothing yet)."""
    return bool((ctx.data.get("step1") or {}).get("copy"))


def run_copy(run: dict) -> dict | None:
    """The `copy` record of a finished run's temperature, if the run was made from the copy (read from its provenance)."""
    return (run.get("download_manifest") or {}).get("copy")


def mark_study(study_yaml) -> None:
    """Make the study of the test series (written by `known_truth.make_study` on the copy) say that its environment is the copy.
    The file is the one the app wrote: read with `safe_load`, written with `safe_dump`."""
    path = Path(study_yaml)
    spec = yaml.safe_load(path.read_text())
    spec["description"] = f"{spec['description']} {study_note()}"
    path.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))
