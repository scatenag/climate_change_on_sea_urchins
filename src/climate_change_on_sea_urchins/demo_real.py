"""The demo on real environmental data: "Try it with real environmental data (Livorno, Copernicus Marine, no account)" (ADR-0025,
the step on the experience of use).

Step 1 is filled with no download and no credentials from a copy of the real environment of the site of the sea-urchin case shipped
with the package (`example_data/livorno_environment/`): the daily sea-surface temperature and the monthly file of the repository's
data, byte for byte, at the commit `provenance.json` records, with the site and the baseline of the case's study file
(`scripts/copy_demo_environment.py` makes it; a test keeps it equal to the recorded checksums). The app never reads data/: it
reads this copy, as package data.

What the copy is. The series were made by the repository's scripts from the Mediterranean products of the catalogue, as the mean
over the sea cells of the box of the study around the site; they are not a download of the app, and the copy records neither the
dataset version nor the grid cells used. The datasets each series may come from (the multiyear one, and the analysis-forecast one
its script falls back to) and the known issues of the copy are in its provenance, each issue tied to the sha256 of the file it was
checked against: nothing of them is written here. They are said wherever the data are shown and travel in every manifest. The
response is the user's choice in step 2 (their file, for measurements taken at that site, or the test series built on this real
temperature): the response measured at the site is not shipped here.

The series are written with the same files as a download (`download.write_result`), so step 2 and `ccsu-run-study` read them as
they read a download; every manifest carries a `copy` record, and the run copies the manifests into `run.json`."""
from __future__ import annotations

import json
import re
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

BUTTON = "🌊 Try it with real environmental data (Livorno, Copernicus Marine, no account)"
CMEMS_CREDIT = "Generated using E.U. Copernicus Marine Service Information"     # the wording the CMEMS licence asks for
PRODUCT_PAGE = "https://data.marine.copernicus.eu/product/{product}/description"
BOX_REASON = "the box the repository's scripts request around the site (bbox_delta of the case's study file)"
NOT_SHIPPED = ("The response measured at this site (the sea-urchin case) is not shipped with this demo: the response is yours in "
               "step 2, your own file or a test series.")
HEATWAVE_NOTE = ("The heatwaves below are found by the generic engine's method (Hobday et al. 2016) on this copy: they "
                 "are not the heatwave catalogue of the published case.")


def provenance() -> dict:
    """What `scripts/copy_demo_environment.py` recorded: the date of the copy, the site and baseline of the case's study file, the
    repository, for each file where it comes from (commit, date, scripts, sha256, period, datasets), and the records checked by hand
    against a file (`known_issues`, `analysis_forecast`), each with the sha256 of that file."""
    return json.loads((COPY / "provenance.json").read_text())


def _file_of(catalog_id: str) -> str:
    return SST_FILE if catalog_id == "sst_daily" else MONTHLY_FILE


def known_issues(catalog_id: str, prov: dict | None = None) -> list[dict]:
    """The known issues of the copy that concern a series, as the provenance records them."""
    prov = prov or provenance()
    return [r for r in prov["known_issues"] if catalog_id in r["variables"]]


def datasets(catalog_id: str, prov: dict | None = None) -> dict:
    """The datasets a series may come from: the multiyear one, the analysis-forecast one its script falls back to and when, and,
    where the provenance knows it, from which month the fallback may have been used and which months it was."""
    prov = prov or provenance()
    out = dict(prov["files"][_file_of(catalog_id)]["datasets"][catalog_id])
    for r in prov["analysis_forecast"]:
        if r["file"] == _file_of(catalog_id):
            out.update(possibly_from=r["possibly_from"], known_months=r["known"].get(catalog_id, []),
                       known_source=source_words(r["source"]))
    return out


def source_words(source: str) -> str:
    """Where a record of the copy was checked, as the page says it: a working document of the repository by what it is, not by
    its path (the provenance file keeps the path)."""
    return re.sub(r"docs/[\w./-]+\.md", "the project's working notes", source)


def issue_line(record: dict, repository: str | None = None) -> str:
    """An issue said with its link and in words (Markdown)."""
    repository = repository or provenance()["repository"]
    n = record["issue"]
    return f"[#{n}]({repository}/issues/{n}) ({record['title']}): {record['text']}"


def mean_words(copy: dict) -> str:
    """How the mean over the box differs in some months, from the issues of a `copy` record that say so ("" when none does)."""
    return "".join(f"; from {r['from_month']} {r['mean_note']} ({issue_line(r, copy['repository']).split(' (')[0]})"
                   for r in copy["known_issues"] if r.get("mean_note"))


def dataset_words(d: dict) -> str:
    """The datasets of a series in words."""
    if d.get("possibly_from"):
        known = f"; known for {', '.join(d['known_months'])} ({d['known_source']})" if d.get("known_months") else ""
        return (f"{d['multiyear']}, possibly from {d['possibly_from']} its analysis-forecast continuation {d['analysis_forecast']} "
                f"({d['fallback']}; the copy does not record which month{known})")
    return f"{d['multiyear']} (its analysis-forecast continuation {d['analysis_forecast']} is {d['fallback']})"


def credit() -> str:
    """The credit the CMEMS licence asks for, with the page of each product the copy comes from (built from the catalogue)."""
    products = list(dict.fromkeys(catalog.get(i).product for i in ["sst_daily", *catalog.monthly_ids()]))
    return f"{CMEMS_CREDIT}: " + ", ".join(f"{p} ({PRODUCT_PAGE.format(product=p)})" for p in products) + "."


def label() -> str:
    return f"Demo (real environment, {provenance()['site']['name']})"


def _read(name: str) -> pd.DataFrame:
    with (COPY / name).open("rb") as f:
        return pd.read_csv(f, parse_dates=["Datetime"])


def _manifest(catalog_id: str, kind: str, prov: dict, column: str, series: pd.DataFrame) -> dict:
    v, name = catalog.get(catalog_id), _file_of(catalog_id)
    d = datasets(catalog_id, prov)
    period = {"start": series["Datetime"].min().date().isoformat(), "end": series["Datetime"].max().date().isoformat()}
    dataset_id = (f"{d['multiyear']}; possibly {d['analysis_forecast']} from {d['possibly_from']}" if d.get("possibly_from")
                  else d["multiyear"])
    return {"format": 1, "kind": kind, "catalog_id": catalog_id,
            "copy": {"note": "A copy of real data shipped with the app, made by the repository's scripts: not a download of the "
                             "app. The dataset version and the grid cells used are not recorded.",
                     "taken_on": prov["taken_on"], "repository": prov["repository"], "file": {"name": name, **{
                         k: prov["files"][name][k] for k in ("from", "commit", "commit_date", "made_by", "sha256", "period")}},
                     "column": column, "datasets": d, "known_issues": known_issues(catalog_id, prov), "credit": credit()},
            "dataset": {"id": dataset_id, "version": "not recorded in the copy", "variable": v.variable,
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
    m = _manifest("sst_daily", "daily_sst", prov, "Temperature", sst)
    missing = [d.date().isoformat() for d in sst.loc[sst.iloc[:, 1].isna(), "Datetime"]]
    m.update(n_days=int(len(sst)), missing_days={"count": len(missing), "days": missing, "truncated": False})
    out = {"sst_daily": download.Result(series=sst, manifest=m)}
    monthly = _read(MONTHLY_FILE)
    for catalog_id in catalog.monthly_ids():
        column = SOURCE_COLUMNS[catalog_id]
        series = pd.DataFrame({"Datetime": monthly["Datetime"], catalog.get(catalog_id).column: monthly[column]})
        mm = _manifest(catalog_id, "monthly_variable", prov, column, series)
        gaps = [d.strftime("%Y-%m") for d in series.loc[series.iloc[:, 1].isna(), "Datetime"]]
        mm.update(n_months=int(len(series)), missing_months={"count": len(gaps), "months": gaps, "truncated": False})
        out[catalog_id] = download.Result(series=series, manifest=mm)
    return out


# ── what is said ─────────────────────────────────────────────────────────────────────────────────

def banner(step1: dict) -> str:
    """The banner of step 1: the site, the periods of the series (from the step's record), the copy, and the credit."""
    p = provenance()
    s, dates = p["site"], sorted({f["commit_date"] for f in p["files"].values()})
    monthly = next(iter(step1["variables"].values()), None)
    periods = f"daily sea temperature {step1['start']} to {step1['end']}" + (
        f", monthly variables {monthly['start'][:7]} to {monthly['end'][:7]}" if monthly else "")
    return (f"**Demo with real environmental data.** The sea temperature and the monthly variables on this page are a copy of "
            f"Copernicus Marine data for the site {s['name']} (latitude {s['lat']}, longitude {s['lon']}), shipped with the app: "
            f"{periods}; copied on {p['taken_on']} from the data of the repository (last updated {', '.join(dates)}). Nothing is "
            f"downloaded and no account is needed. The response is your choice in step 2: your own file, or a test series. "
            f"{credit()}")


def reminder() -> str:
    """The badge under the header of the page, the one place the demo is said outside step 1 and the results."""
    return (f"**Demo with real environmental data** for {provenance()['site']['name']}: a copy of Copernicus Marine data shipped "
            "with the app, no download and no account (where it comes from and its known issues: step 1, *Show details*).")


def upload_guard() -> str:
    s = provenance()["site"]
    return (f"Only for measurements taken at or near {s['name']} ({s['lat']}, {s['lon']}): the environment of this demo is that "
            "site's. For another site, press \"← Change choice\" at the top and choose \"Use my own data\", with a download.")


def study_note() -> str:
    p = provenance()
    issues = ", ".join(f"#{r['issue']} {r['title']}" for r in p["known_issues"])
    return (f"The environment is a copy of real Copernicus Marine data for the site {p['site']['name']}, shipped with the app and "
            f"copied on {p['taken_on']}; known issues: {issues}. {credit()}")


def results_banner(copy: dict, run: dict | None = None) -> str:
    """The banner of the results, from the run's own record of the copy; when the run's response is a test series and its split
    date is the one the app sets (`run.json`: the declaration and the parameters), that it is for illustration."""
    text = (f"**The environment of these results is real data**: a copy of Copernicus Marine data shipped with the app (copied on "
            f"{copy['taken_on']}), with the known issues said in the Data section. The response is the one of step 2.")
    p = (run or {}).get("parameters") or {}
    date = app_split_date((run or {}).get("response_manifest"))
    if date and p.get("split_date") == date and p.get("split_date_basis") == "external":
        text += f" {split_note(date)}"
    return text


def copy_note(manifests: list[dict]) -> str:
    """Where the environmental series of a run come from, from the run's own manifests: the files, the datasets, the issues."""
    copies = [m["copy"] for m in manifests if m and m.get("copy")]
    files = {c["file"]["name"]: c["file"] for c in copies}
    issues = {r["issue"]: (r, c["repository"]) for c in copies for r in c["known_issues"]}
    lines = [f"These environmental series are a copy of real data shipped with the app, copied on {copies[0]['taken_on']}: "
             + "; ".join(f"{n} from {f['from']} at commit {f['commit'][:7]} ({f['commit_date']}), made by {', '.join(f['made_by'])}"
                         for n, f in files.items())
             + ". The dataset version and the grid cells used are not recorded in the copy."]
    lines += [f"Datasets: " + "; ".join(f"{m['catalog_id']}: {dataset_words(m['copy']['datasets'])}" for m in manifests
                                         if m and m.get("copy")) + "."]
    lines += ["Known issues: " + " ".join(issue_line(r, repo) for r, repo in issues.values())]
    lines += [copies[0]["credit"]]
    return " ".join(lines)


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

    def record(catalog_id, r) -> dict:
        m = r.manifest
        return {"dataset": catalog.get(catalog_id).dataset_multiyear, "product": dict(m["product"]), "box": list(box),
                "copy": m["copy"], "start": m["period"]["obtained"]["start"], "end": m["period"]["obtained"]["end"], "seconds": None}

    variables = {i: {"label": catalog.get(i).label, "column": catalog.get(i).column, **record(i, r), "n_months": r.manifest["n_months"],
                     "missing_months": r.manifest["missing_months"]["count"], "csv": str(paths[i]), "note": None}
                 for i, r in results.items() if i != step_site.CATALOG_ID}
    m = results[step_site.CATALOG_ID].manifest
    ctx.data["step1"] = {"inputs_key": ("demo-real", prov["taken_on"]), "site": dict(m["site"]), "baseline": tuple(prov["baseline"]),
                         "start_note": None, **record(step_site.CATALOG_ID, results[step_site.CATALOG_ID]), "n_days": m["n_days"],
                         "missing_days": m["missing_days"]["count"], "csv": str(paths[step_site.CATALOG_ID]),
                         "variables": variables}
    ctx.data["step1_view"] = step_site.build_view(paths[step_site.CATALOG_ID], tuple(prov["baseline"]))
    ctx.label = label()


def is_real(ctx) -> bool:
    """Whether the session's step 1 is this demo (not a download, not the synthetic demo, not nothing yet)."""
    return bool((ctx.data.get("step1") or {}).get("copy"))


def run_copy(run: dict) -> dict | None:
    """The `copy` record of a finished run's temperature, if the run was made from the copy (read from its provenance)."""
    return (run.get("download_manifest") or {}).get("copy")


# ── the split date of the test series (B5c, PROVISIONAL, ADR-0025) ─────────────────────────────────

SPLIT_RULE = "1 January of the year nearest the middle of the period of the test series"


def split_date_for(first_month: str, last_month: str) -> str:
    """The split date the app gives the test series on the copy: 1 January of the year nearest the middle of its period, from
    the first day of `first_month` to the last day of `last_month` (YYYY-MM); on a tie the earlier. Computed from the period,
    never typed, and never from the values: a date external to the data, as the before/after analyses read it."""
    start = pd.Period(first_month, "M").start_time
    middle = start + (pd.Period(last_month, "M").end_time.normalize() + pd.Timedelta(days=1) - start) / 2
    nearest = min((pd.Timestamp(year, 1, 1) for year in (middle.year, middle.year + 1)), key=lambda d: (abs(d - middle), d))
    return nearest.date().isoformat()


def split_note(date: str) -> str:
    return (f"Split date {date} set by the app at {SPLIT_RULE}, for illustration, so that the before/after analyses run: it is "
            "not an event.")


def app_split_date(truth: dict | None) -> str | None:
    """The date the rule gives a test series, from its declaration (None for a response that is not a test series)."""
    if not truth or truth.get("kind") != "synthetic_response":
        return None
    return split_date_for(truth["months"]["first"], truth["months"]["last"])


def mark_study(study_yaml, truth: dict | None = None) -> None:
    """Make the study of the test series (written by `known_truth.make_study` on the copy) say that its environment is the copy;
    with `truth`, the declaration of the test series, give it the split date of the rule (`split_date_for`, basis `external`)
    and say so in its description. Never for an uploaded file: this is called only for the test series, and without `truth`
    when the user declared a split date of their own. The file is the one the app wrote: read with `safe_load`, written with
    `safe_dump`."""
    path = Path(study_yaml)
    spec = yaml.safe_load(path.read_text())
    spec["description"] = f"{spec['description']} {study_note()}"
    date = app_split_date(truth)
    if date:
        spec["description"] += f" {split_note(date)}"
        for response in spec["responses"]:
            response.update(split_date=date, split_date_basis="external")
    path.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))
