from pathlib import Path

from litmus.copilot import LitmusCopilot


def test_zero_turn_report_is_inconclusive_and_null_levels(tmp_path: Path):
    resume_txt = tmp_path / "resume.txt"
    resume_txt.write_text("Projects\nDemoApp\n", encoding="utf-8")
    jd = tmp_path / "jd.md"
    jd.write_text(
        "# Role\n## Requirements\nMust have:\n- Python: write clean code.\n",
        encoding="utf-8",
    )

    copilot = LitmusCopilot()
    brief = copilot.start(
        resume={"pdf_path": str(tmp_path / "resume.pdf"), "text_path": str(resume_txt)},
        repos=[],
        job_description={"path": str(jd)},
        build_results=[],
        mode="copilot",
    )
    assert brief["summary"]
    notes = copilot.notes()
    assert set(notes.keys()) == {"verified", "contradicted", "unclear"}

    report = copilot.report()
    assert report["verdict"] == "Inconclusive"
    assert report["skills"]["ownership"]["level"] is None


def test_ai_only_mode_stops_cleanly_after_probe(tmp_path: Path):
    resume_txt = tmp_path / "resume.txt"
    resume_txt.write_text("Projects\nDemoApp\n", encoding="utf-8")
    jd = tmp_path / "jd.md"
    jd.write_text("# Role\n## Requirements\nMust have:\n- Python: clean code.\n", encoding="utf-8")

    copilot = LitmusCopilot()
    copilot.start(
        resume={"pdf_path": str(tmp_path / "resume.pdf"), "text_path": str(resume_txt)},
        repos=[],
        job_description={"path": str(jd)},
        build_results=[],
        mode="ai_only",
    )
    stopped = False
    for _ in range(10):
        sug = copilot.suggest()
        if sug["question"] is None:
            assert sug["reason"]
            stopped = True
            break
        assert copilot.asked(sug["question"]) == {}
        fb = copilot.record("It is a Python CLI tool I built.")
        assert fb["assessment"]
        assert "follow_up" in fb

    assert stopped is True


def test_rank_works_on_fresh_instance_without_start():
    copilot = LitmusCopilot()
    res = copilot.rank(
        job_description={"path": "/nonexistent/unused_in_phase1.md"},
        reports=[
            {"candidate": "candidate_02", "report": {"verdict": "Inconclusive"}},
            {"candidate": "candidate_01", "report": {"verdict": "Inconclusive"}},
        ],
    )
    assert [r["candidate"] for r in res["ranking"]] == ["candidate_01", "candidate_02"]
