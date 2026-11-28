"""The workflow that checks the download against the real service uses the repository's Copernicus secrets: they must reach one
step only, and nothing must be published unless that step checked its outputs for them."""
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "verify_download.yml"


@pytest.fixture(scope="module")
def steps():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["verify"]["steps"]


def test_the_secrets_reach_the_comparison_step_only(steps):
    holders = [s for s in steps if "secrets" in yaml.safe_dump(s)]
    assert [s.get("id") for s in holders] == ["compare"]
    assert "scripts/verify_download.py" in holders[0]["run"]
    assert yaml.safe_dump(yaml.safe_load(WORKFLOW.read_text())).count("secrets") == 2


def test_the_artifact_is_published_only_when_the_comparison_step_checked_its_outputs(steps):
    uploads = [s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact")]
    assert len(uploads) == 1
    # always(): the outputs of a failed comparison are wanted; the output of the step: only if they were checked
    assert uploads[0]["if"] == "always() && steps.compare.outputs.publish == 'true'"
    assert uploads[0]["with"]["path"] == "${{ runner.temp }}/download-check"
    assert '"$RUNNER_TEMP/download-check"' in next(s for s in steps if s.get("id") == "compare")["run"]


def test_nothing_else_sends_files_out_of_the_runner(steps):
    for s in steps:
        if "uses" in s:
            assert s["uses"].split("@")[0] in {"actions/checkout", "actions/setup-python", "actions/upload-artifact"}
    runs = " ".join(s.get("run", "") for s in steps)
    for forbidden in ("curl", "wget", "git push", "gh ", "GITHUB_OUTPUT", "publish="):
        assert forbidden not in runs, forbidden
