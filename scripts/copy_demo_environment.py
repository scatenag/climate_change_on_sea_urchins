"""Copy the real environment of the Livorno site into the package, for the demo on real data (`demo_real`).

The generic app never reads data/ (one boundary for the data, and data/ is not installed with the package): the demo reads a
copy shipped under the package, made by this script. The two files are copied byte for byte, at the commit that last changed
each of them (refused if the working copy differs from it), and `provenance.json` records, for each:
- that commit, its date, the scripts of the repository that made it, its sha256 and its period;
- the datasets each series can come from, read from those scripts: the multiyear one, and the analysis-forecast one the script
  falls back to.
The site and the baseline are those of the study file of the case, the repository's address that of pyproject.toml: none is
written here.

Known issues. `known_issues` and `analysis_forecast` of provenance.json are what was checked by hand against a file (the issues
of the repository, and what is known of the months taken from the analysis-forecast product); each record names that file and the
sha256 it was checked against. A new copy keeps a record only while its file has the same sha256: when the file changes, the
record is dropped and said, to be checked again against the new file and written back by hand.
tests/test_demo_real.py keeps the copy equal to the recorded checksums and, where git can read the commit, to the file at that
commit, and every record tied to the sha256 of its file.

    python scripts/copy_demo_environment.py          # from the root of the repository
"""
from __future__ import annotations

import ast
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from climate_change_on_sea_urchins import catalog                  # noqa: E402
from climate_change_on_sea_urchins.study_spec import load_study    # noqa: E402

STUDY = "examples/livorno_paracentrotus/study.yaml"
OUT = ROOT / "src" / "climate_change_on_sea_urchins" / "example_data" / "livorno_environment"
DAILY_SCRIPT, MONTHLY_SCRIPT, UPDATE_SCRIPT = ("scripts/fetch_copernicus_daily.py", "scripts/fetch_copernicus.py",
                                               "scripts/fetch_copernicus_update.py")
FILES = {                                     # the copy: the file of data/ it comes from, and the scripts that made that file
    "sst_daily.csv": ("data/sst_daily.csv", [DAILY_SCRIPT]),
    "env_copernicus.csv": ("data/env_copernicus.csv", [MONTHLY_SCRIPT, UPDATE_SCRIPT]),
}
CHECKED = ("known_issues", "analysis_forecast")    # the records checked by hand against a file


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout.strip()


def _assignments(path: Path) -> dict:
    """The constants and literal lists assigned at the top of a script (read, never run)."""
    out = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def datasets() -> dict[str, dict]:
    """For each file, by catalogue id: the multiyear dataset and the analysis-forecast one its script falls back to, and when."""
    daily = _assignments(ROOT / DAILY_SCRIPT)
    sst = catalog.get("sst_daily")
    assert daily["DATASET_ID"] == sst.dataset_multiyear, "the daily script and the catalogue name different datasets"
    out = {"sst_daily.csv": {"sst_daily": {"multiyear": daily["DATASET_ID"], "analysis_forecast": daily["DATASET_ID_FALLBACK"],
                                           "fallback": f"used by {DAILY_SCRIPT} only if the multiyear download fails"}}}
    by_multiyear = {d["my_id"]: d["anfc_id"] for d in _assignments(ROOT / UPDATE_SCRIPT)["DATASETS"]}
    out["env_copernicus.csv"] = {i: {"multiyear": catalog.get(i).dataset_multiyear,
                                     "analysis_forecast": by_multiyear[catalog.get(i).dataset_multiyear],
                                     "fallback": f"used by {UPDATE_SCRIPT} for the months it adds when the multiyear request fails"}
                                 for i in catalog.monthly_ids()}
    return out


def carry(old: dict, files: dict) -> tuple[dict, list[str]]:
    """The records of `CHECKED` that still hold: those whose file has the sha256 they were checked against. Returns them and a
    line for each record dropped."""
    kept, dropped = {}, []
    for key in CHECKED:
        kept[key] = []
        for record in old.get(key, []):
            sha = (files.get(record["file"]) or {}).get("sha256")
            if sha == record["checked_against_sha256"]:
                kept[key].append(record)
            else:
                dropped.append(f"{key}: {record.get('title', record)} was checked against another {record['file']}: "
                               "check it again and write it back by hand")
    return kept, dropped


def _period(path: Path, monthly: bool) -> dict:
    days = pd.read_csv(path, usecols=["Datetime"], parse_dates=["Datetime"])["Datetime"]
    fmt = "%Y-%m" if monthly else "%Y-%m-%d"
    return {"first": days.min().strftime(fmt), "last": days.max().strftime(fmt)}


def main() -> int:
    study = load_study(ROOT / STUDY)
    site = study.sites[0]
    old_path = OUT / "provenance.json"
    old = json.loads(old_path.read_text()) if old_path.is_file() else {}
    OUT.mkdir(parents=True, exist_ok=True)
    sources = datasets()
    files = {}
    for name, (source, made_by) in FILES.items():
        if _git("status", "--porcelain", "--", source):
            print(f"{source} differs from its last commit: commit it (or restore it) first", file=sys.stderr)
            return 1
        commit, date = _git("log", "-1", "--format=%H %cs", "--", source).split()
        shutil.copyfile(ROOT / source, OUT / name)
        files[name] = {"from": source, "commit": commit, "commit_date": date, "made_by": made_by,
                       "sha256": hashlib.sha256((OUT / name).read_bytes()).hexdigest(),
                       "period": _period(OUT / name, monthly=name != "sst_daily.csv"), "datasets": sources[name]}
    kept, dropped = carry(old, files)
    provenance = {
        "format": 2,
        "taken_on": dt.date.today().isoformat(),
        "study": STUDY,
        "repository": tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["urls"]["Repository"],
        "site": {"id": site.id, "name": site.name, "lat": site.lat, "lon": site.lon, "bbox_delta": site.bbox_delta},
        "baseline": [study.mhw_climatology.baseline_start_year, study.mhw_climatology.baseline_end_year],
        "files": files,
        **kept,
    }
    old_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")
    print(f"copied {', '.join(files)} into {OUT.relative_to(ROOT)}")
    for line in dropped:
        print(f"DROPPED {line}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
