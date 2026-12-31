"""The monthly update of data/env_copernicus.csv (scripts/fetch_copernicus_update.py) writes a month only when every variable has
a value for it (D1d, 31/12, by delegation of the project owner; issue #88). A month with a missing variable is not written, and
neither is any month after it, so that the next run asks for it again; the run then ends with status 3 (MONTHS_LEFT_OUT), which
the workflow tells from a crash. When no variable gives anything (the month is not published yet) nothing is written and the run
ends normally.

The script runs against a stand-in for the download: no copernicusmarine, no credentials, no service."""
import importlib.util
import sys
import types
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "fetch_copernicus_update.py"
COLUMNS = ["Temperature", "Salinity", "O2", "pH", "CO2"]
VALUE = {"Temperature": 20.0, "Salinity": 38.0, "O2": 230.0, "pH": 8.1, "CO2": 400.0}


@pytest.fixture
def script(monkeypatch, tmp_path):
    for name in ("copernicusmarine", "xarray"):                # imported by the script, never used here
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    spec = importlib.util.spec_from_file_location("fetch_copernicus_update_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "env_copernicus.csv"
    pd.DataFrame({"Datetime": ["2026-08-01", "2026-09-01"], **{c: [VALUE[c]] * 2 for c in COLUMNS}}).to_csv(out, index=False)
    monkeypatch.setattr(module, "OUT_PATH", out)

    class Today(date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 5)
    monkeypatch.setattr(module, "date", Today)
    return module


def _run(module, monkeypatch, months: dict, nan: dict | None = None):
    """months[column]: the months the stand-in gives for that variable (None: it fails on both datasets)."""
    asked = []

    def fetch_variable(cfg, start, end):
        asked.append((cfg["column"], start, end))
        if months[cfg["column"]] is None:
            raise RuntimeError(f"Could not fetch {cfg['name']}")
        index = pd.DatetimeIndex(months[cfg["column"]])
        values = [np.nan if m in (nan or {}).get(cfg["column"], ()) else VALUE[cfg["column"]] for m in months[cfg["column"]]]
        return pd.Series(values, index=index, name=cfg["column"])
    monkeypatch.setattr(module, "fetch_variable", fetch_variable)
    try:
        module.main()
        code = 0
    except SystemExit as e:
        code = e.code
    return code, pd.read_csv(module.OUT_PATH, parse_dates=["Datetime"]), asked


def _written(df):
    return [d.strftime("%Y-%m") for d in df["Datetime"]]


ALL = ["2026-10-01", "2026-11-01"]


def test_the_months_every_variable_has_are_written(script, monkeypatch, capsys):
    code, df, asked = _run(script, monkeypatch, {c: ALL for c in COLUMNS})
    assert code == 0 and _written(df) == ["2026-08", "2026-09", "2026-10", "2026-11"]
    assert df[COLUMNS].notna().all().all()
    assert {(s, e) for _, s, e in asked} == {("2026-10-01", "2026-12-01")}


def test_a_variable_that_fails_while_the_others_arrive_writes_nothing_and_fails(script, monkeypatch, capsys):
    code, df, _ = _run(script, monkeypatch, {**{c: ["2026-10-01"] for c in COLUMNS}, "Temperature": None})
    assert code == script.MONTHS_LEFT_OUT == 3 and _written(df) == ["2026-08", "2026-09"]
    out = capsys.readouterr().out
    assert "2026-10: no Temperature" in out and "not written" in out


def test_a_month_one_variable_lacks_is_not_written_nor_any_after_it(script, monkeypatch, capsys):
    code, df, _ = _run(script, monkeypatch, {**{c: ALL for c in COLUMNS}, "Temperature": ["2026-10-01"]})
    assert code == script.MONTHS_LEFT_OUT == 3 and _written(df) == ["2026-08", "2026-09", "2026-10"]
    assert "2026-11: no Temperature" in capsys.readouterr().out


def test_a_complete_month_after_a_missing_one_is_withheld(script, monkeypatch, capsys):
    code, df, _ = _run(script, monkeypatch, {**{c: ALL for c in COLUMNS}, "Temperature": ["2026-11-01"]})
    assert code == script.MONTHS_LEFT_OUT == 3 and _written(df) == ["2026-08", "2026-09"]      # 2026-11 alone would leave 2026-10 behind for good
    out = capsys.readouterr().out
    assert "2026-10: no Temperature" in out and "2026-11: withheld, an earlier month is missing" in out


def test_a_month_after_one_no_variable_has_is_withheld(script, monkeypatch, capsys):
    code, df, _ = _run(script, monkeypatch, {c: ["2026-11-01"] for c in COLUMNS})
    assert code == script.MONTHS_LEFT_OUT == 3 and _written(df) == ["2026-08", "2026-09"]      # 2026-10 is not published by any product yet
    assert "2026-11: withheld, an earlier month is missing" in capsys.readouterr().out


def test_a_month_every_variable_gives_without_a_value_is_reported(script, monkeypatch, capsys):
    code, df, _ = _run(script, monkeypatch, {c: ["2026-10-01"] for c in COLUMNS}, nan={c: ["2026-10-01"] for c in COLUMNS})
    assert code == script.MONTHS_LEFT_OUT and _written(df) == ["2026-08", "2026-09"]
    assert "2026-10: no Temperature, Salinity, O2, pH, CO2" in capsys.readouterr().out


def test_a_missing_value_counts_as_a_missing_variable(script, monkeypatch, capsys):
    code, df, _ = _run(script, monkeypatch, {c: ALL for c in COLUMNS}, nan={"CO2": ["2026-10-01"]})
    assert code == script.MONTHS_LEFT_OUT == 3 and _written(df) == ["2026-08", "2026-09"]
    assert "2026-10: no CO2" in capsys.readouterr().out


def test_a_month_not_published_yet_writes_nothing_and_is_not_an_error(script, monkeypatch, capsys):
    code, df, _ = _run(script, monkeypatch, {c: None for c in COLUMNS})
    assert code == 0 and _written(df) == ["2026-08", "2026-09"]


def test_a_month_not_written_is_asked_for_again_at_the_next_run(script, monkeypatch, capsys):
    _run(script, monkeypatch, {**{c: ALL for c in COLUMNS}, "Temperature": None})
    code, df, asked = _run(script, monkeypatch, {c: ALL for c in COLUMNS})
    assert {s for _, s, _ in asked} == {"2026-10-01"} and code == 0
    assert _written(df) == ["2026-08", "2026-09", "2026-10", "2026-11"] and df[COLUMNS].notna().all().all()
