"""Copy the real environment of the Livorno site into the package, for the demo on real data (`demo_real`).

The generic app never reads data/ (one boundary for the data, and data/ is not installed with the package): the demo reads a
copy shipped under the package, made by this script. The two files are copied byte for byte, at the commit that last changed
each of them (refused if the working copy differs from it), and `provenance.json` records, for each, that commit, its date, the
script of the repository that made it and its sha256; the site and the baseline are those of the study file of the case, never
written here. tests/test_demo_real.py keeps the copy equal to the recorded checksums and, where git can read the commit, to
the file at that commit.

    python scripts/copy_demo_environment.py          # from the root of the repository
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from climate_change_on_sea_urchins.study_spec import load_study    # noqa: E402

STUDY = "examples/livorno_paracentrotus/study.yaml"
OUT = ROOT / "src" / "climate_change_on_sea_urchins" / "example_data" / "livorno_environment"
FILES = {                                     # the copy: the file of data/ it comes from, and the scripts that made that file
    "sst_daily.csv": ("data/sst_daily.csv", ["scripts/fetch_copernicus_daily.py"]),
    "env_copernicus.csv": ("data/env_copernicus.csv", ["scripts/fetch_copernicus.py", "scripts/fetch_copernicus_update.py"]),
}


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout.strip()


def main() -> int:
    study = load_study(ROOT / STUDY)
    site = study.sites[0]
    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, (source, made_by) in FILES.items():
        if _git("status", "--porcelain", "--", source):
            print(f"{source} differs from its last commit: commit it (or restore it) first", file=sys.stderr)
            return 1
        commit, date = _git("log", "-1", "--format=%H %cs", "--", source).split()
        shutil.copyfile(ROOT / source, OUT / name)
        files[name] = {"from": source, "commit": commit, "commit_date": date, "made_by": made_by,
                       "sha256": hashlib.sha256((OUT / name).read_bytes()).hexdigest()}
    provenance = {
        "format": 1,
        "taken_on": dt.date.today().isoformat(),
        "study": STUDY,
        "site": {"id": site.id, "name": site.name, "lat": site.lat, "lon": site.lon, "bbox_delta": site.bbox_delta},
        "baseline": [study.mhw_climatology.baseline_start_year, study.mhw_climatology.baseline_end_year],
        "files": files,
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"copied {', '.join(files)} into {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
