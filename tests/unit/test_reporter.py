from __future__ import annotations

import subprocess
from pathlib import Path

from litmus.config import LitmusConfig
from litmus.evidence import EvidenceVault
from litmus.interview.planner import prepare_interview
from litmus.interview.reporter import generate_report
from litmus.interview.state_machine import InterviewStateMachine
from litmus.llm import MockLLM


def _make_repo_env(tmp_path: Path, bulk_rebrand: bool = False):
    repo = tmp_path / "app-repo"
    repo.mkdir(parents=True)
    env = {
        "GIT_AUTHOR_NAME": "Dev Author",
        "GIT_AUTHOR_EMAIL": "dev@example.com",
        "GIT_COMMITTER_NAME": "Dev Author",
        "GIT_COMMITTER_EMAIL": "dev@example.com",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, env=env, capture_output=True)
    if bulk_rebrand:
        (repo / "LICENSE").write_text("MIT License\n\nCopyright (c) 2024 Other Person\n", encoding="utf-8")
        (repo / "README.md").write_text("Finished code for Tutorial by Other Person (https://other.example)\n", encoding="utf-8")
        (repo / "app.py").write_text("\n".join(f"x_{i} = {i}" for i in range(60)) + "\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=repo, check=True, env=env, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init dump"], cwd=repo, check=True, env=env, capture_output=True)
        (repo / "README.md").write_text("# My App\nBuilt from scratch.\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=repo, check=True, env=env, capture_output=True)
        subprocess.run(["git", "commit", "-m", "Update README"], cwd=repo, check=True, env=env, capture_output=True)
    else:
        (repo / "store.py").write_text(
            "import sqlite3\n\nclass DataStore:\n    def save_item(self, key):\n        return key\n",
            encoding="utf-8",
        )
        (repo / "test_store.py").write_text(
            "from store import DataStore\n\ndef test_save():\n    assert DataStore().save_item('k') == 'k'\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "."], cwd=repo, check=True, env=env, capture_output=True)
        subprocess.run(["git", "commit", "-m", "Add DataStore"], cwd=repo, check=True, env=env, capture_output=True)

    resume = tmp_path / "resume.txt"
    resume.write_text(
        "Dev Author\ndev@example.com\n\nPROJECTS\nApp Repo (Python)\n"
        "https://gitforge.example/dev/app-repo\n"
        "- Built App Repo from scratch in Python with sqlite3 tests.\n",
        encoding="utf-8",
    )
    jd = tmp_path / "jd.md"
    jd.write_text(
        "# Backend Intern\n## Requirements\nMust have:\n"
        "- Python: writes Python services.\n- SQL: uses SQLite.\n",
        encoding="utf-8",
    )
    blog = tmp_path / "build.log"
    blog.write_text("Ran 1 test in 0.01s\nOK\n", encoding="utf-8")
    return prepare_interview(
        resume={"pdf_path": str(tmp_path / "r.pdf"), "text_path": str(resume)},
        repos=[{"name": "app-repo", "url": "https://gitforge.example/dev/app-repo", "path": str(repo)}],
        job_description={"path": str(jd)},
        build_results=[
            {
                "repo": "app-repo",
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
        mode="ai_only",
        config=LitmusConfig(),
        llm=MockLLM(),
    )


def test_reporter_returns_inconclusive_on_zero_turns_and_declares_heuristics(tmp_path: Path):
    ctx = _make_repo_env(tmp_path, bulk_rebrand=False)
    sm = InterviewStateMachine(ctx, MockLLM(), LitmusConfig())
    rep = generate_report(sm)

    assert rep.verdict == "Inconclusive"
    assert rep.projects[0].verdict == "Inconclusive"
    assert rep.skills.ownership.level is None
    assert all(jf.level is None for jf in rep.job_fit)
    assert len(rep.job_fit) == 2
    assert len(rep.heuristics) >= 4


def test_reporter_verifies_genuine_author_with_paired_evidence(tmp_path: Path):
    ctx = _make_repo_env(tmp_path, bulk_rebrand=False)
    sm = InterviewStateMachine(ctx, MockLLM(), LitmusConfig())

    answer = (
        "I wrote DataStore.save_item in store.py using sqlite3 and tested it in test_store.py; "
        "because SQLite serializes writes, the trade-off was simplicity over concurrency, and to scale "
        "I would add connection pooling or switch to PostgreSQL."
    )
    for _ in range(5):
        sug = sm.suggest()
        if sug.question is None:
            break
        sm.asked(sug.question)
        sm.record(answer)

    rep = generate_report(sm)
    assert rep.verdict == "Author"
    assert EvidenceVault.has_repo_evidence(rep.evidence)
    assert EvidenceVault.has_answer_evidence(rep.evidence)
    assert rep.projects[0].verdict == "Author"
    assert rep.skills.understanding.level is not None and rep.skills.understanding.level >= 3
    assert any(jf.level is not None and jf.level >= 2 for jf in rep.job_fit)


def test_reporter_marks_not_author_only_with_forensic_and_conversation_contradiction(tmp_path: Path):
    ctx = _make_repo_env(tmp_path, bulk_rebrand=True)
    sm = InterviewStateMachine(ctx, MockLLM(), LitmusConfig())

    sug = sm.suggest()
    assert sug.question is not None
    sm.asked(sug.question)
    sm.record("I wrote every single file myself from scratch, no one else contributed.")

    rep = generate_report(sm)
    assert rep.verdict == "Not Author"
    assert rep.projects[0].verdict == "Not Author"
    assert EvidenceVault.has_repo_evidence(rep.evidence)
    assert EvidenceVault.has_answer_evidence(rep.evidence)
