"""The monthly update of the environmental data fails when it leaves months out (D1d, 31/12, issue #88): the job must still
commit the EC50 and the months that were written, and then end in failure so that it is seen. Any other failure of the script
stops the job, as before."""
import os
import stat
import subprocess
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


def _update_step(steps):
    return steps[_index(steps, lambda s: "python scripts/fetch_copernicus_update.py" in s.get("run", ""))]


@pytest.mark.parametrize("exit_code,step_fails", [(0, False), (3, False), (1, True), (2, True)])
def test_only_months_left_out_let_the_job_go_on(steps, tmp_path, exit_code, step_fails):
    step = _update_step(steps)
    assert step["id"] == "copernicus_update" and not any(s.get("continue-on-error") for s in steps)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python"
    python.write_text(f"#!/bin/sh\nexit {exit_code}\n")                 # the script, as it ends
    python.chmod(python.stat().st_mode | stat.S_IEXEC)
    output = tmp_path / "github_output"
    output.write_text("")
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "GITHUB_OUTPUT": str(output)}
    done = subprocess.run(["bash", "-e", "-c", step["run"]], env=env)       # GitHub runs `run` with bash -e
    assert (done.returncode != 0) == step_fails
    assert output.read_text().strip() == f"code={exit_code}"


def test_the_job_ends_in_failure_after_the_push_when_months_were_left_out(steps):
    push = _index(steps, lambda s: "git push origin main" in s.get("run", ""))
    last = steps[-1]
    assert last["if"] == "steps.copernicus_update.outputs.code == '3'"
    assert "exit 1" in last["run"] and "::error::" in last["run"]
    assert push == len(steps) - 2
