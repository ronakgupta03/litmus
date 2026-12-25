from __future__ import annotations

import subprocess
from pathlib import Path

from litmus.evidence import EvidenceVault
from litmus.forensics.build_parser import analyze_build_result


def _make_repo_with_gitignore(repo: Path) -> None:
    repo.mkdir()
    env = {
        "GIT_AUTHOR_NAME": "Dev",
        "GIT_AUTHOR_EMAIL": "dev@example.com",
        "GIT_COMMITTER_NAME": "Dev",
        "GIT_COMMITTER_EMAIL": "dev@example.com",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, env=env, capture_output=True)
    (repo / ".gitignore").write_text("build/\ncore.*\n*.o\n", encoding="utf-8")
    (repo / "main.cpp").write_text('#include "core.hpp"\nint main() { return 0; }\n', encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, env=env, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, env=env, capture_output=True)


def test_build_parser_diagnoses_gitignore_hidden_header_failure(tmp_path: Path):
    repo = tmp_path / "emberkv"
    _make_repo_with_gitignore(repo)
    build_log = tmp_path / "build.log"
    build_log.write_text(
        "g++ -std=c++17 main.cpp\nmain.cpp:1:10: fatal error: core.hpp: No such file or directory\nmake: *** [Makefile:4: all] Error 1\n",
        encoding="utf-8",
    )
    br = {
        "repo": "emberkv",
        "status": "failure",
        "environment": "Docker image gcc:14.2.0",
        "build_command": "make",
        "build_exit_code": 2,
        "build_log_path": str(build_log),
        "run_command": None,
        "run_exit_code": None,
        "run_output_path": None,
    }
    vault = EvidenceVault(
        repos={"emberkv": str(repo)},
        resume_text="",
        job_description_text="",
        build_texts={"emberkv": [build_log.read_text(encoding="utf-8")]},
    )

    rep = analyze_build_result(br, vault)
    assert rep.build_status == "failure"
    assert rep.run_failed_despite_build_success is False
    assert rep.diagnosis is not None
    assert "core.hpp" in rep.diagnosis
    assert ".gitignore" in rep.diagnosis
    assert "core.*" in rep.diagnosis
    assert len(rep.evidence_ids) >= 2


def test_build_parser_extracts_test_counts_package_banner_and_run_failure(tmp_path: Path):
    build_log = tmp_path / "build.log"
    build_log.write_text("> plainstack-kanban@1.0.0 test\n# tests 27\n# pass 27\n# fail 0\n", encoding="utf-8")
    run_out = tmp_path / "run_output.txt"
    run_out.write_text("Ran 27 tests in 0.14s\nFAILED (failures=2)\n", encoding="utf-8")
    br = {
        "repo": "sprint-board",
        "status": "success",
        "environment": "node:22",
        "build_command": "npm test",
        "build_exit_code": 0,
        "build_log_path": str(build_log),
        "run_command": "npm run check",
        "run_exit_code": 1,
        "run_output_path": str(run_out),
    }
    vault = EvidenceVault(
        repos={},
        resume_text="",
        job_description_text="",
        build_texts={"sprint-board": [build_log.read_text(), run_out.read_text()]},
    )

    rep = analyze_build_result(br, vault)
    assert rep.build_status == "success"
    assert rep.run_failed_despite_build_success is True
    assert rep.runner_package_name == "plainstack-kanban"
    assert rep.tests_total == 27
    assert rep.tests_failed == 2
    assert rep.evidence_ids
