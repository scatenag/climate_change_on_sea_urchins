"""The advanced options of step 2 in the demo (ADR-0025): the demo's study holds the split date of the rule (`demo.mark_study`,
`demo.planned_split_date`), so the options start from it, say nothing about a missing split date, and the user's changes are applied over the demo's marks. Through
streamlit.testing from app.py, with the isolation of the demo's tests (no download, no Copernicus)."""
from __future__ import annotations

import yaml

from climate_change_on_sea_urchins import demo, step_response
from test_demo import _demo_from_landing, _isolated  # noqa: F401  (the fixture is autouse: no download, no Copernicus)
from test_step_advanced import _generate, _set, _shown, _test_branch, _w
from test_step_response import _ctx

SPLIT = ("response", "split_date")
DEMO_DATE = "2009-01-01"          # the rule's date for the test series of the synthetic demo (tests/test_minor_fixes.py)
MISSING = "it needs a split date, and the study declares none"


def _study(at) -> dict:
    return yaml.safe_load((_ctx(at).workdir / step_response.STUDY_DIR / "study.yaml").read_text())


def test_in_the_demo_the_split_date_option_starts_from_the_demo_date_and_nothing_says_it_is_missing():
    at = _test_branch(_demo_from_landing())
    assert not at.exception, [e.value for e in at.exception]
    assert _w(at, SPLIT).value == DEMO_DATE
    assert MISSING not in _shown(at)
    at = _generate(at)
    response = _study(at)["responses"][0]
    assert response["split_date"] == DEMO_DATE and response["split_date_basis"] == "external"


def test_in_the_demo_the_options_are_applied_over_the_demo_marks():
    at = _test_branch(_demo_from_landing())
    at = _set(at, ("analysis", "alpha"), 0.01)
    study = _study(_generate(at))
    assert study["analysis"]["alpha"] == 0.01
    assert demo.STUDY_NOTE.format(seed=demo.DEMO_SEED) in study["description"]
    assert study["responses"][0]["split_date"] == DEMO_DATE
    at = _set(at, SPLIT, "")                     # emptied by the user: the demo's date does not come back
    assert MISSING in _shown(at)
    study = _study(_generate(at))
    assert study["responses"][0].get("split_date") is None
    at = _set(at, SPLIT, "2012-06-01")
    assert _study(_generate(at))["responses"][0]["split_date"] == "2012-06-01"
