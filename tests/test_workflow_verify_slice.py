"""The workflow of the vertical slice check uses the repository's Copernicus secrets in two steps, each with its own folder of
files: each folder is published only when its own step checked it for the credentials."""
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "verify_slice.yml"


@pytest.fixture(scope="module")
def steps():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["verify"]["steps"]


def test_the_secrets_reach_the_two_checking_steps_only(steps):
    holders = [s for s in steps if "secrets" in yaml.safe_dump(s)]
    assert [s.get("id") for s in holders] == ["home", "slice"]
    assert yaml.safe_dump(yaml.safe_load(WORKFLOW.read_text())).count("secrets") == 4
    assert 'scripts/verify_home_clean.py "$RUNNER_TEMP/home-check"' in holders[0]["run"]
    assert 'scripts/verify_slice.py "$RUNNER_TEMP/slice-check"' in holders[1]["run"]


def test_each_folder_is_published_only_when_its_own_step_checked_it(steps):
    uploads = {s["with"]["name"]: s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact")}
    assert set(uploads) == {"home-check", "slice-check"}
    for name, step_id in (("home-check", "home"), ("slice-check", "slice")):
        assert uploads[name]["if"] == f"always() && steps.{step_id}.outputs.publish == 'true'"
        assert uploads[name]["with"]["path"] == "${{ runner.temp }}/" + name        # one folder: never the other step's


def test_nothing_else_sends_files_out_of_the_runner(steps):
    for s in steps:
        if "uses" in s:
            assert s["uses"].split("@")[0] in {"actions/checkout", "actions/setup-python", "actions/upload-artifact"}
    runs = " ".join(s.get("run", "") for s in steps)
    for forbidden in ("curl", "wget", "git push", "gh ", "GITHUB_OUTPUT", "publish="):
        assert forbidden not in runs, forbidden
