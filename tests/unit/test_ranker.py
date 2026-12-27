from pathlib import Path

from litmus.interview.ranker import rank_candidates


def _report(verdict: str, jf_levels: list[tuple[str, int | None]], skill_lvl: int | None) -> dict:
    return {
        "verdict": verdict,
        "evidence": [],
        "summary": "Summary",
        "projects": [{"name": "P1", "repo": "p1", "verdict": verdict, "evidence": []}],
        "skills": {
            "ownership": {"level": skill_lvl, "evidence": []},
            "understanding": {"level": skill_lvl, "evidence": []},
            "design_reasoning": {"level": skill_lvl, "evidence": []},
        },
        "job_fit": [{"requirement": r, "level": lvl, "evidence": []} for r, lvl in jf_levels],
        "heuristics": [],
    }


def test_ranker_orders_by_ownership_and_weighted_job_fit_and_notes_uncertainty(tmp_path: Path):
    jd = tmp_path / "jd.md"
    jd.write_text(
        "# Intern\n## Requirements\nMust have:\n"
        "- Python: core backend.\n- Testing: unit tests.\n\n"
        "Nice to have:\n- HTTP API: experience with REST.\n",
        encoding="utf-8",
    )

    reports = [
        {
            "candidate": "cand_not_author",
            "report": _report("Not Author", [("Python: core backend.", 4), ("Testing: unit tests.", 4)], 4),
        },
        {
            "candidate": "cand_inconclusive",
            "report": _report("Inconclusive", [("Python: core backend.", 3), ("Testing: unit tests.", 3)], 3),
        },
        {
            "candidate": "cand_author_low_fit",
            "report": _report("Author", [("Python: core backend.", 1), ("Testing: unit tests.", 1)], 2),
        },
        {
            "candidate": "cand_author_high_fit",
            "report": _report("Author", [("Python: core backend.", 4), ("Testing: unit tests.", 3)], 3),
        },
    ]

    r1 = rank_candidates({"path": str(jd)}, reports)
    r2 = rank_candidates({"path": str(jd)}, list(reversed(reports)))

    # Bit-for-bit deterministic regardless of input ordering!
    assert r1 == r2
    order = [item.candidate for item in r1.ranking]
    assert order[0] == "cand_author_high_fit"
    assert order[-1] == "cand_not_author"
    # Inconclusive must NOT be treated as Not Author, and its reason must mention uncertainty
    inc_item = next(item for item in r1.ranking if item.candidate == "cand_inconclusive")
    assert order.index("cand_inconclusive") < order.index("cand_not_author")
    assert "inconclusive" in inc_item.reason.lower() or "uncertain" in inc_item.reason.lower()
