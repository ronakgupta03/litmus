from __future__ import annotations

import subprocess
from pathlib import Path

from litmus.config import LitmusConfig
from litmus.evidence import EvidenceVault
from litmus.interview.planner import prepare_interview
from litmus.llm import MockLLM


def _git(repo: Path, args: list[str], author: str, email: str, ts: int) -> None:
    env = {
        "GIT_AUTHOR_NAME": author,
        "GIT_AUTHOR_EMAIL": email,
        "GIT_COMMITTER_NAME": author,
        "GIT_COMMITTER_EMAIL": email,
        "GIT_AUTHOR_DATE": f"{ts} +0000",
        "GIT_COMMITTER_DATE": f"{ts} +0000",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    subprocess.run(["git", *args], cwd=repo, check=True, env=env, capture_output=True)


def test_prepare_interview_ranks_by_jd_checks_claims_and_sets_pii_free_prefix(tmp_path: Path):
    # Repo 1: relevant Python REST API, but claims Redis & JWT which are unchecked TODOs
    api_repo = tmp_path / "note-api"
    api_repo.mkdir()
    _git(api_repo, ["init", "-b", "main"], "Riya Sharma", "riya@example.com", 1700000000)
    (api_repo / "README.md").write_text(
        "# Note API\n## Planned\n- [ ] Add Redis cache\n- [ ] Add JWT auth\n",
        encoding="utf-8",
    )
    (api_repo / "server.py").write_text(
        "from http.server import HTTPServer\n\ndef handle_notes():\n    return []\n",
        encoding="utf-8",
    )
    (api_repo / "test_server.py").write_text(
        "from server import handle_notes\n\ndef test_notes():\n    assert handle_notes() == []\n",
        encoding="utf-8",
    )
    _git(api_repo, ["add", "."], "Riya Sharma", "riya@example.com", 1700000000)
    _git(api_repo, ["commit", "-m", "Add note HTTP server"], "Riya Sharma", "riya@example.com", 1700000000)

    # Repo 2: less relevant JS canvas game
    game_repo = tmp_path / "raft-game"
    game_repo.mkdir()
    _git(game_repo, ["init", "-b", "main"], "Riya Sharma", "riya@example.com", 1700000000)
    (game_repo / "game.js").write_text("function drawCanvas() { return 1; }\n", encoding="utf-8")
    _git(game_repo, ["add", "."], "Riya Sharma", "riya@example.com", 1700000000)
    _git(game_repo, ["commit", "-m", "Add canvas game"], "Riya Sharma", "riya@example.com", 1700000000)

    resume_path = tmp_path / "resume.txt"
    resume_path.write_text(
        "Riya Sharma\n"
        "riya@example.com | Jaipur, Rajasthan | https://gitforge.example/riya-s\n\n"
        "EDUCATION\n"
        "B.Tech CSE, Desert Tech College, Jaipur | CGPA 9.1\n\n"
        "SKILLS\n"
        "Python, REST APIs, JavaScript\n\n"
        "PROJECTS\n"
        "Raft Game - 2D browser game (JS) | Jan 2026\n"
        "https://gitforge.example/riya-s/raft-game\n"
        "- Built a 2D canvas game in plain JavaScript.\n\n"
        "Note API - HTTP note service (Python) | Feb 2026\n"
        "https://gitforge.example/riya-s/note-api\n"
        "- Built an HTTP REST server in Python for storing notes.\n"
        "- Added Redis caching and JWT authentication on every endpoint.\n",
        encoding="utf-8",
    )
    jd_path = tmp_path / "jd.md"
    jd_path.write_text(
        "# Backend Python Intern\n\n"
        "## Requirements\n\n"
        "Must have:\n\n"
        "- Python: writes clean Python backend services.\n"
        "- REST APIs: builds HTTP endpoints and tests them.\n\n"
        "Nice to have:\n\n"
        "- Redis: caching experience.\n",
        encoding="utf-8",
    )
    api_log = tmp_path / "api_build.log"
    api_log.write_text("Ran 1 test in 0.01s\nOK\n", encoding="utf-8")
    game_log = tmp_path / "game_build.log"
    game_log.write_text("ok\n", encoding="utf-8")

    llm = MockLLM()
    ctx = prepare_interview(
        resume={"pdf_path": str(tmp_path / "resume.pdf"), "text_path": str(resume_path)},
        repos=[
            {"name": "raft-game", "url": "https://gitforge.example/riya-s/raft-game", "path": str(game_repo)},
            {"name": "note-api", "url": "https://gitforge.example/riya-s/note-api", "path": str(api_repo)},
        ],
        job_description={"path": str(jd_path)},
        build_results=[
            {
                "repo": "raft-game",
                "status": "success",
                "environment": "node:22",
                "build_command": "node -c game.js",
                "build_exit_code": 0,
                "build_log_path": str(game_log),
                "run_command": "node game.js",
                "run_exit_code": 0,
                "run_output_path": str(game_log),
            },
            {
                "repo": "note-api",
                "status": "success",
                "environment": "python:3.12",
                "build_command": "python -m unittest",
                "build_exit_code": 0,
                "build_log_path": str(api_log),
                "run_command": "python -m unittest",
                "run_exit_code": 0,
                "run_output_path": str(api_log),
            },
        ],
        mode="copilot",
        config=LitmusConfig(),
        llm=llm,
    )

    # Note API must rank above Raft Game for a Python Backend JD
    assert [p.repo for p in ctx.brief.projects] == ["note-api", "raft-game"]

    note_proj = ctx.brief.projects[0]
    statuses = {c.claim: c.status for c in note_proj.claims}
    assert any("Redis" in k and v == "contradicted" for k, v in statuses.items())
    assert any("HTTP REST server" in k and v == "verified" for k, v in statuses.items())

    # Every verified/contradicted claim and statement must carry repo evidence (0 warnings!)
    for proj in ctx.brief.projects:
        for c in proj.claims:
            if c.status in ("verified", "contradicted"):
                assert EvidenceVault.has_repo_evidence(c.evidence)
        for st in proj.statements:
            assert EvidenceVault.has_repo_evidence(st.evidence)

    # Plan covers all 4 areas
    assert {p.area for p in ctx.brief.plan} == {"ownership", "understanding", "design_reasoning", "job_fit"}
    assert len(ctx.probes) >= 4

    # Prefix cache was set and contains ZERO PII
    assert ctx.prefix_text
    low_prefix = ctx.prefix_text.lower()
    for pii in ("riya", "sharma", "jaipur", "rajasthan", "desert tech", "9.1"):
        assert pii not in low_prefix
