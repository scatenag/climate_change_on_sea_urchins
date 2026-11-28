"""scripts/verify_slice.py (the manual check of M1.6) end to end without the network: a stand-in for
ccsu-download-sst puts the frozen fixture SST where the real download would, and the script must generate, run
and verify, and report. The real service is not touched here (that is the workflow's job)."""
import importlib.util
import json
import os
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("verify_slice", ROOT / "scripts" / "verify_slice.py")
vs = importlib.util.module_from_spec(spec); spec.loader.exec_module(vs)


@pytest.fixture(autouse=True)
def _credentials_to_look_for(monkeypatch):
    """The script allows publication only with both credentials to look for, as in the workflow; the tests that need others set them."""
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_USERNAME", "fixture-user-name")
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", "fixture-pass-word")
SST = ROOT / "tests" / "fixtures" / "paper_mpb_2026" / "data" / "sst_daily.csv"


def _fake_downloader(folder: Path, *, ok=True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / "ccsu-download-sst"
    exe.write_text(f"""#!{sys.executable}
import shutil, sys
from pathlib import Path
a = sys.argv[1:]
if not {ok!r}:
    print("error: no data", file=sys.stderr); raise SystemExit(1)
out = Path(a[a.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
shutil.copyfile({str(SST)!r}, out / "sst_daily.csv")
print("8644 days written")
""")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return folder


def test_the_script_downloads_generates_runs_and_verifies(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(_fake_downloader(tmp_path / "bin")) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(ROOT / "src"), str(ROOT)]))
    assert vs.main([str(tmp_path / "out"), "1"]) == 0
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["failures"] == [] and [r["point"]["name"] for r in summary["results"]] == ["adriatico", "ionio"]
    assert all(s["verdict"]["recovered"] for r in summary["results"] for s in r["seeds"])
    assert all((s["verdict"]["known_lag"], s["verdict"]["signal_share_of_variance"]) == (3, 0.5) for r in summary["results"] for s in r["seeds"])
    assert "recovered in every case" in (tmp_path / "out" / "summary.md").read_text()


def test_a_failed_download_is_reported_not_hidden(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(_fake_downloader(tmp_path / "bin", ok=False)) + os.pathsep + os.environ["PATH"])
    assert vs.main([str(tmp_path / "out"), "1"]) == 1
    assert "download failed" in (tmp_path / "out" / "summary.md").read_text()


def test_the_credentials_in_an_output_are_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(_fake_downloader(tmp_path / "bin", ok=False)) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_USERNAME", "no data")        # a value that the outputs do contain
    assert vs.main([str(tmp_path / "out"), "1"]) == 2


def _result(point):
    return {"point": point, "download": {"returncode": 1, "seconds": 1.0, "stdout": "", "stderr": "error: no data"}, "seeds": []}


@pytest.mark.parametrize("name,content", [("toolbox.log", b"pass-word secret"), ("cube.nc", b"\x00pass-word%20secret\xff"),
                                          ("a/.hidden", b'{"p": "pass-word secret"}')], ids=["log", "binary-url", "hidden-json"])
def test_a_credential_in_any_file_keeps_the_folder_unpublished(tmp_path, monkeypatch, name, content):
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", "pass-word secret")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "gh_output"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "gh_summary"))
    def run_point(point, seeds, out):
        f = out / name; f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(content)
        return _result(point)
    monkeypatch.setattr(vs, "run_point", run_point)
    assert vs.main([str(tmp_path / "out"), "1"]) == 2
    assert not (tmp_path / "gh_output").exists() and not (tmp_path / "gh_summary").exists()


def test_a_checked_folder_is_published_also_when_the_expectations_fail(tmp_path, monkeypatch):
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", "pass-word secret")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "gh_output"))
    monkeypatch.setattr(vs, "run_point", lambda point, seeds, out: _result(point))
    assert vs.main([str(tmp_path / "out"), "1"]) == 1
    assert (tmp_path / "gh_output").read_text() == "publish=true\n"


@pytest.mark.parametrize("missing", ["COPERNICUSMARINE_SERVICE_USERNAME", "COPERNICUSMARINE_SERVICE_PASSWORD"])
@pytest.mark.parametrize("empty", [True, False], ids=["empty", "absent"])
def test_without_both_credentials_nothing_is_published(tmp_path, monkeypatch, missing, empty):
    monkeypatch.setenv(missing, "") if empty else monkeypatch.delenv(missing)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "gh_output"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "gh_summary"))
    monkeypatch.setattr(vs, "run_point", lambda point, seeds, out: _result(point))
    assert vs.main([str(tmp_path / "out"), "1"]) == 2
    assert not (tmp_path / "gh_output").exists() and not (tmp_path / "gh_summary").exists()
