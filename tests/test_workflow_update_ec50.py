"""The monthly update of the environmental data fails when it leaves months out (D1d, 31/12, issue #88): the job must still
commit the EC50 and the months that were written, and then end in failure so that it is seen."""
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "update_ec50.yml"


@pytest.fixture(scope="module")
def steps():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["update"]["steps"]


def _index(steps, predicate):
    [i] = [i for i, s in enumerate(steps) if predicate(s)]
    return i


def test_a_failed_copernicus_update_does_not_stop_the_rest_of_the_job(steps):
    i = _index(steps, lambda s: "python scripts/fetch_copernicus_update.py" in s.get("run", ""))
    assert steps[i]["id"] == "copernicus_update" and steps[i]["continue-on-error"] is True
    assert [s for s in steps if s.get("continue-on-error")] == [steps[i]]


def test_the_job_ends_in_failure_after_the_push_when_the_copernicus_update_failed(steps):
    push = _index(steps, lambda s: "git push origin main" in s.get("run", ""))
    last = steps[-1]
    assert last["if"] == "steps.copernicus_update.outcome == 'failure'"
    assert "exit 1" in last["run"] and "::error::" in last["run"]
    assert push == len(steps) - 2
