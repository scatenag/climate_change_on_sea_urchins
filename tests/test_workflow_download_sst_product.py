"""The manual workflow that downloads the case study's SST from the first day of the product (use of the repository's
Copernicus secrets): it must be manual only, write nothing to the repository, give the secrets to one step, read the first
day from the catalogue and publish the series as an artifact."""
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "download_sst_product.yml"


@pytest.fixture(scope="module")
def wf():
    return yaml.safe_load(WORKFLOW.read_text())


def _steps(wf):
    return wf["jobs"]["download"]["steps"]


def test_it_runs_only_by_hand(wf):
    triggers = wf.get("on", wf.get(True))
    assert set(triggers) == {"workflow_dispatch"}


def test_it_is_one_job_with_nothing_set_at_job_level(wf):
    assert set(wf["jobs"]) == {"download"}
    job = wf["jobs"]["download"]
    assert not {"env", "permissions", "environment", "services", "container", "outputs", "needs"} & set(job)


def test_it_cannot_write_to_the_repository(wf):
    assert wf["permissions"] == {"contents": "read"}
    checkout = next(s for s in _steps(wf) if str(s.get("uses", "")).startswith("actions/checkout"))
    assert checkout["uses"] == "actions/checkout@v4" and checkout["with"] == {"persist-credentials": False}
    for s in _steps(wf):
        if "uses" in s:
            assert s["uses"].split("@")[0] in {"actions/checkout", "actions/setup-python", "actions/upload-artifact"} and "@v" in s["uses"]
    text = WORKFLOW.read_text().lower()
    for forbidden in ("git commit", "git push", "git add", "git  ", "gh pr", "gh api", "ssh-key", "deploy", "curl", "wget"):
        assert forbidden not in text, forbidden


def test_the_secrets_reach_one_step_only_and_as_environment_of_that_step(wf):
    dump = yaml.safe_dump(wf)                         # the parsed workflow: comments are not in it
    assert dump.count("secrets") == 2                 # the username and the password, nothing else (no toJSON(secrets), no secrets['x'])
    holders = [s for s in _steps(wf) if "secrets" in yaml.safe_dump(s)]
    assert len(holders) == 1 and holders[0]["name"] == "Download the series"
    assert holders[0]["env"] == {"COPERNICUSMARINE_SERVICE_USERNAME": "${{ secrets.COPERNICUSMARINE_SERVICE_USERNAME }}",
                                 "COPERNICUSMARINE_SERVICE_PASSWORD": "${{ secrets.COPERNICUSMARINE_SERVICE_PASSWORD }}"}
    run = holders[0]["run"].replace('echo "First day of the product: $START"', "")      # the one line that prints, a date
    # the toolbox reads the two variables by itself: the script never names, prints or exports them
    for forbidden in ("COPERNICUSMARINE", "set -x", "echo", "printenv", "env ", "export", "GITHUB_ENV", "login", "${{"):
        assert forbidden not in run, forbidden


def test_the_first_day_is_read_from_the_catalogue_not_written_in_the_workflow(wf):
    import re
    run = next(s for s in _steps(wf) if s.get("name") == "Download the series")["run"]
    assert "coverage_of(catalog.get('sst_daily')).start.isoformat()" in run and '"--start", sys.argv[1]' in run
    assert "--end" not in run and not re.search(r"(19|20)\d\d-?\d\d-?\d\d", run)


def test_the_site_is_the_case_studys_not_numbers_written_in_the_workflow(wf):
    run = next(s for s in _steps(wf) if s.get("name") == "Download the series")["run"]
    for expected in ('"--lat", str(config.SITE_LAT)', '"--lon", str(config.SITE_LON)', '"--bbox-delta", str(config.BBOX_DELTA)', '"--name", config.SITE_NAME'):
        assert expected in run, expected
    assert "check=True" in run and '"--out", "sst-full-product"' in run
    assert run.count("subprocess.run(") == 1 and run.count("ccsu-download-sst") == 1        # one command, and it is the download


def test_the_series_is_published_as_an_artifact_even_if_the_download_fails_halfway_once_checked(wf):
    up = next(s for s in _steps(wf) if str(s.get("uses", "")).startswith("actions/upload-artifact"))
    assert up["uses"] == "actions/upload-artifact@v4"
    assert up["with"] == {"name": "sst-full-product", "path": "sst-full-product", "if-no-files-found": "warn", "retention-days": 14}
    # only what the download step's check has passed: a credential in a file, or a step stopped before the check, publishes nothing
    assert up["if"] == "always() && steps.download.outputs.publish == 'true'"
    assert next(s for s in _steps(wf) if s.get("name") == "Download the series")["id"] == "download"


REAL_ROOT = Path(__file__).resolve().parent.parent


def _run_the_step(wf, tmp_path, *, download_status=0, content="nothing here"):
    """The step's own shell script, as the runner runs it (bash -e), with `python` replaced for the two calls that would reach
    the service: reading the first day and downloading. The credential check is the real one."""
    import os, shutil, stat, subprocess, sys
    run = next(s for s in _steps(wf) if s.get("name") == "Download the series")["run"]
    bin_ = tmp_path / "bin"; bin_.mkdir()
    fake = bin_ / "python"
    fake.write_text(f"""#!/usr/bin/env bash
if [ "$1" = "-c" ]; then echo 1987-01-01; exit 0; fi
if [ "$1" = "-" ]; then cat > /dev/null; mkdir -p sst-full-product; printf '%s' "$FAKE_CONTENT" > sst-full-product/sst_daily.csv; exit "$FAKE_STATUS"; fi
exec "{sys.executable}" "$@"
""")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    shutil.copytree(REAL_ROOT / "scripts", tmp_path / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    env = {**os.environ, "PATH": f"{bin_}{os.pathsep}{os.environ['PATH']}", "GITHUB_OUTPUT": str(tmp_path / "gh_output"),
           "FAKE_CONTENT": content, "FAKE_STATUS": str(download_status), "PYTHONDONTWRITEBYTECODE": "1",
           "COPERNICUSMARINE_SERVICE_USERNAME": "a-user-name", "COPERNICUSMARINE_SERVICE_PASSWORD": "a-pass-word"}
    r = subprocess.run(["bash", "-e", "-c", run], cwd=tmp_path, env=env, capture_output=True, text=True)
    out = tmp_path / "gh_output"
    return r.returncode, out.read_text() if out.exists() else ""


@pytest.mark.parametrize("status", [0, 3])
def test_a_clean_folder_is_allowed_and_the_step_keeps_the_downloads_exit_status(wf, tmp_path, status):
    assert _run_the_step(wf, tmp_path, download_status=status) == (status, "publish=true\n")


@pytest.mark.parametrize("status", [0, 3])
def test_a_credential_in_the_folder_fails_the_step_and_allows_nothing(wf, tmp_path, status):
    code, output = _run_the_step(wf, tmp_path, download_status=status, content="x a-pass-word y")
    assert code == 2 and output == ""
