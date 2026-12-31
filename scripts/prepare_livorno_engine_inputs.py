"""Prepare the inputs of `ccsu-run-study` for the Livorno case (`examples/livorno_paracentrotus/study_engine.yaml`) from the
files of a data folder of the repository (`data/`, or the frozen fixture `tests/fixtures/paper_mpb_2026/data`).

Nothing is downloaded and nothing is computed: the values are copied as they are, a missing one stays missing. The output
folder gets
- `ec50_trials.csv`: one row per trial from `ec50_raw.csv` (`Datetime`, `ID`, `EC50` and the three negative-control
  replicates), ordered by date and then by `ID`, the order of ties of the case's pipeline (the study says `tie_order:
  file_order`);
- `sst_daily.csv`: the daily SST of `sst_daily.csv`;
- one file per monthly variable of the catalogue, named as a download names it (`<catalogue id>.csv`), with the column of
  the catalogue, from the column of `env_copernicus.csv` that holds it (`demo_real.SOURCE_COLUMNS`, the same map the demo on
  real data reads). No manifest is written: the files are not a download.

The paths are arguments; the output folder may not be the data folder nor inside it, and it must be new or empty (so the
script never overwrites another data folder, such as data/ or the fixture).

    python scripts/prepare_livorno_engine_inputs.py --data data --out /some/folder
    ccsu-run-study examples/livorno_paracentrotus/study_engine.yaml --inputs /some/folder --out /another/folder
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from climate_change_on_sea_urchins import catalog, download          # noqa: E402
from climate_change_on_sea_urchins.demo_real import SOURCE_COLUMNS    # noqa: E402

TRIALS_FILE = "ec50_trials.csv"
TRIAL_COLUMNS = ["Datetime", "ID", "EC50", "ctrl_neg_rep1", "ctrl_neg_rep2", "ctrl_neg_rep3"]


def prepare(data_dir: Path, out_dir: Path) -> list[Path]:
    """Write the inputs into `out_dir` (created if missing) from the files of `data_dir`; return the files written."""
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    if out_dir == data_dir or data_dir in out_dir.parents:
        raise ValueError(f"the output folder {out_dir} is the data folder or inside it: choose another one")
    if out_dir.is_dir() and any(out_dir.iterdir()):     # never over another data folder, the fixture or earlier inputs
        raise ValueError(f"the output folder {out_dir} is not empty: choose a new or empty one")
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    raw = pd.read_csv(data_dir / "ec50_raw.csv", parse_dates=["Datetime"])
    trials = raw.sort_values(["Datetime", "ID"], kind="stable")[TRIAL_COLUMNS]
    trials = trials.assign(Datetime=trials["Datetime"].dt.strftime("%Y-%m-%d"))
    trials.to_csv(out_dir / TRIALS_FILE, index=False)
    written.append(out_dir / TRIALS_FILE)

    sst = pd.read_csv(data_dir / "sst_daily.csv", parse_dates=["Datetime"])
    sst = pd.DataFrame({"Datetime": sst["Datetime"].dt.strftime("%Y-%m-%d"),
                        catalog.get("sst_daily").column: sst["Temperature"]})
    sst.to_csv(out_dir / "sst_daily.csv", index=False)
    written.append(out_dir / "sst_daily.csv")

    env = pd.read_csv(data_dir / "env_copernicus.csv", parse_dates=["Datetime"])
    for catalog_id in catalog.monthly_ids():
        name, _ = download.series_files(catalog_id)
        pd.DataFrame({"Datetime": env["Datetime"].dt.strftime("%Y-%m-%d"),
                      catalog.get(catalog_id).column: env[SOURCE_COLUMNS[catalog_id]]}).to_csv(out_dir / name, index=False)
        written.append(out_dir / name)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True, help="folder with ec50_raw.csv, sst_daily.csv and env_copernicus.csv")
    ap.add_argument("--out", type=Path, required=True, help="folder the inputs are written to (not the data folder)")
    args = ap.parse_args(argv)
    try:
        written = prepare(args.data, args.out)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {len(written)} files into {args.out}: {', '.join(p.name for p in written)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
