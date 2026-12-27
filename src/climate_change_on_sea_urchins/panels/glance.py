"""The results at a glance: one card per section of the results page.

Everything comes from `analyses.json` and from each panel's own `glance(out)`: how many analyses of the section ran and how many
are off or failed, the tests they performed (their own count, `tests` in analyses.json), and, for each analysis that ran, what its
panel counts and how (`panels.count_line`), so that the card and the panel agree by construction. The headline of the section is
the first headline a panel of the section gives, whole. Nothing is chosen among the tests: no result is put forward as "the"
finding, and an error of a panel stays on its card.
"""
from __future__ import annotations

from pathlib import Path

from . import count_line, glance_of


def section_cards(out: Path, grouped: dict[str, list[dict]]) -> list[dict]:
    """For each section with something to show (`grouped`: the entries of panels.render_sections, data panels as {"id": ...}):
    the analyses that ran, are off and failed, the tests performed, one (label, line) per analysis that ran, and the first headline
    of the section (of its first entry that gives one)."""
    cards = []
    for section, entries in grouped.items():
        if not entries:
            continue
        states = [e for e in entries if "status" in e]
        ran = [s for s in states if s["status"] == "runs"]
        given = {e["id"]: glance_of(e["id"], out) for e in entries if e.get("status", "runs") == "runs"}
        cards.append({"section": section, "ran": len(ran), "off": sum(s["status"] == "not_applicable" for s in states),
                      "failed": sum(s["status"] == "failed" for s in states),
                      "tests": sum(int(s.get("tests") or 0) for s in ran),
                      "lines": [(s["label"], count_line(given[s["id"]])) for s in ran],
                      "headline": next((g["headline"] for g in given.values() if g.get("headline")), None)})
    return cards
