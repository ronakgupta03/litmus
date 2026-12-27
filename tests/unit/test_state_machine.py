from __future__ import annotations

import subprocess
from pathlib import Path

from litmus.config import LitmusConfig
from litmus.interview.planner import prepare_interview
from litmus.interview.state_machine import InterviewStateMachine
from litmus.llm import MockLLM


def _make_ctx(tmp_path: Path, mode: str = "ai_only"):
    repo = tmp_path / "parcel-api"
    repo.mkdir()
    env = {
        "GIT_AUTHOR_NAME": "Dev User",
        "GIT_AUTHOR_EMAIL": "dev@example.com",
        "GIT_COMMITTER_NAME": "Dev User",
        "GIT_COMMITTER_EMAIL": "dev@example.com",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, env=env, capture_output=True)
    (repo / "store.py").write_text(
        "import sqlite3\n\nclass ParcelStore:\n    def add_event(self, parcel_id, status):\n        return (parcel_id, status)\n",
        encoding="utf-8",
    )
    (repo / "test_store.py").write_text(
        "from store import ParcelStore\n\ndef test_add():\n    assert ParcelStore().add_event(1, 'ok')\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, env=env, capture_output=True)
    subprocess.run(["git", "commit", "-m", "Add SQLite ParcelStore"], cwd=repo, check=True, env=env, capture_output=True)

    resume = tmp_path / "resume.txt"
    resume.write_text(
        "Dev User\ndev@example.com\n\nPROJECTS\nParcel API (Python)\n"
        "https://gitforge.example/dev/parcel-api\n"
        "- Built ParcelStore with sqlite3 and unittest tests.\n",
        encoding="utf-8",
    )
    jd = tmp_path / "jd.md"
    jd.write_text(
        "# Backend Intern\n## Requirements\nMust have:\n"
        "- Python: clean backend code.\n- SQL: SQLite queries.\n",
        encoding="utf-8",
    )
    blog = tmp_path / "build.log"
    blog.write_text("Ran 1 test in 0.01s\nOK\n", encoding="utf-8")

    return prepare_interview(
        resume={"pdf_path": str(tmp_path / "r.pdf"), "text_path": str(resume)},
        repos=[{"name": "parcel-api", "url": "https://gitforge.example/dev/parcel-api", "path": str(repo)}],
        job_description={"path": str(jd)},
        build_results=[
            {
                "repo": "parcel-api",
                "status": "success",
                "environment": "python:3.12",
                "build_command": "python -m unittest",
                "build_exit_code": 0,
                "build_log_path": str(blog),
                "run_command": "python -m unittest",
                "run_exit_code": 0,
                "run_output_path": str(blog),
            }
        ],
        mode=mode,
        config=LitmusConfig(),
        llm=MockLLM(),
    )


def test_state_machine_drills_deeper_on_vague_answer_and_adapts_to_custom_question(tmp_path: Path):
    ctx = _make_ctx(tmp_path, mode="copilot")
    sm = InterviewStateMachine(ctx, MockLLM(), LitmusConfig())

    s1 = sm.suggest()
    assert s1.question is not None
    # Human interviewer ignores suggestion and asks custom question about ParcelStore.add_event
    sm.asked("How does ParcelStore.add_event in store.py store events in sqlite3?")
    fb1 = sm.record("It works well and handles everything nicely.")
    assert fb1.follow_up is not None  # vague answer triggers follow-up

    s2 = sm.suggest()
    assert s2.question == fb1.follow_up

    # Now candidate gives concrete technical answer
    sm.asked(s2.question or "")
    fb2 = sm.record(
        "In store.py ParcelStore.add_event takes parcel_id and status and inserts into sqlite3; "
        "because concurrent writes can lock, I would add a transaction lock if scaling."
    )
    assert fb2.follow_up is None
    notes = sm.notes()
    assert len(notes.verified) >= 1


def test_ai_only_mode_stops_automatically_once_four_areas_covered(tmp_path: Path):
    ctx = _make_ctx(tmp_path, mode="ai_only")
    sm = InterviewStateMachine(ctx, MockLLM(), LitmusConfig())

    strong_answer = (
        "In store.py I wrote ParcelStore.add_event using sqlite3 and tested it in test_store.py; "
        "because SQLite serializes writes, the trade-off was simplicity over concurrency, and to scale "
        "under new constraints I would move to a connection pool or PostgreSQL."
    )
    stopped_turn = None
    for step in range(1, 11):
        sug = sm.suggest()
        if sug.question is None:
            stopped_turn = step
            break
        sm.asked(sug.question)
        sm.record(strong_answer)

    assert stopped_turn is not None
    assert 4 <= len(sm.turns) <= 7
