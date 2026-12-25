from __future__ import annotations

import subprocess
from pathlib import Path

from litmus.evidence import EvidenceVault, normalize_quote


def _init_sample_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "GIT_AUTHOR_NAME": "Test Dev",
        "GIT_AUTHOR_EMAIL": "dev@example.com",
        "GIT_COMMITTER_NAME": "Test Dev",
        "GIT_COMMITTER_EMAIL": "dev@example.com",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, env=env, capture_output=True)
    (repo_dir / "src").mkdir()
    (repo_dir / "src" / "app.py").write_bytes(b"def hello():\n    return 'world'\n")
    (repo_dir / "empty.txt").write_bytes(b"")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, env=env, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=repo_dir, check=True, env=env, capture_output=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, env=env).decode().strip()
    return sha


def test_normalize_quote_matches_harness_rules():
    assert normalize_quote("  hello\t\tworld\r\nnext  line ") == "hello world next line"
    assert normalize_quote("   \n\t  ") == ""


def test_evidence_vault_validates_and_deduplicates_all_six_types(tmp_path: Path):
    repo_dir = tmp_path / "demo-repo"
    sha = _init_sample_repo(repo_dir)

    vault = EvidenceVault(
        repos={"demo-repo": str(repo_dir)},
        resume_text="Built DemoApp with Python\nand SQLite caching.",
        job_description_text="- Python: write clean, tested services.",
        build_texts={"demo-repo": ["gcc ok\nRan 12 tests in 0.1s", "ALL TESTS PASSED"]},
    )

    e_code = vault.add_code("demo-repo", "src/app.py", 1, 2, label="hello function")
    e_code_dup = vault.add_code("demo-repo", "src/app.py", 1, 2, label="duplicate")
    assert e_code == "E1"
    assert e_code_dup == "E1"

    e_commit = vault.add_commit("demo-repo", sha[:7], label="initial commit")
    assert e_commit == "E2"
    # Should normalize to full 40-char lowercase SHA
    assert vault.hydrate(["E2"])[0].commit == sha  # type: ignore[union-attr]

    e_build_plain = vault.add_build("demo-repo")
    e_build_quote = vault.add_build("demo-repo", quote="Ran 12 tests")
    e_resume = vault.add_resume("DemoApp with Python and SQLite")
    e_jd = vault.add_job_description("write clean, tested services.")
    assert None not in (e_build_plain, e_build_quote, e_resume, e_jd)

    vault.register_answer(1, "I wrote hello() in src/app.py to return world.")
    e_ans = vault.add_answer(1, "I wrote hello() in src/app.py")
    assert e_ans is not None

    hydrated = vault.hydrate(["E1", e_ans, "E999", "E1"])
    assert len(hydrated) == 2
    assert vault.has_repo_evidence(hydrated) is True
    assert vault.has_answer_evidence(hydrated) is True


def test_evidence_vault_rejects_harness_traps(tmp_path: Path):
    repo_dir = tmp_path / "demo-repo"
    _init_sample_repo(repo_dir)

    vault = EvidenceVault(
        repos={"demo-repo": str(repo_dir)},
        resume_text="Built DemoApp in Python.",
        job_description_text="- Python: clean code",
        build_texts={"demo-repo": ["Build log line", "Run output line"]},
    )

    # Out-of-bounds line range (src/app.py has 2 lines)
    assert vault.add_code("demo-repo", "src/app.py", 1, 3) is None
    assert vault.add_code("demo-repo", "src/app.py", 2, 1) is None
    # Empty 0-byte file cannot be cited
    assert vault.add_code("demo-repo", "empty.txt", 1, 1) is None
    # Bad path segments
    assert vault.add_code("demo-repo", "/src/app.py", 1, 1) is None
    assert vault.add_code("demo-repo", "../app.py", 1, 1) is None
    assert vault.add_code("demo-repo", "src//app.py", 1, 1) is None
    # Missing file & unknown repo
    assert vault.add_code("demo-repo", "src/missing.py", 1, 1) is None
    assert vault.add_code("unknown-repo", "src/app.py", 1, 1) is None
    # Bad commit SHA
    assert vault.add_commit("demo-repo", "deadbeef1234567") is None
    assert vault.add_commit("demo-repo", "123") is None
    # Case-sensitive quote check & cross-file build quote rejection
    assert vault.add_resume("built demoapp") is None
    assert vault.add_build("demo-repo", quote="Build log line Run output line") is None
    # Empty answer trap & unrecorded turn trap
    vault.register_answer(1, "   \n\t ")
    assert vault.add_answer(1, "anything") is None
    assert vault.add_answer_excerpt(1) is None
    assert vault.add_answer(2, "future turn") is None


def test_evidence_vault_handles_crlf_and_non_ascii_line_breaks_like_harness(tmp_path: Path):
    repo_dir = tmp_path / "line-repo"
    repo_dir.mkdir()
    env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "t@example.com",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, env=env, capture_output=True)
    # Contains embedded \r without \n: str.splitlines() would say 2 lines, harness b"\n" split says 1 line!
    (repo_dir / "tricky.txt").write_bytes(b"part1\rpart2\n")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, env=env, capture_output=True)
    subprocess.run(["git", "commit", "-m", "add tricky"], cwd=repo_dir, check=True, env=env, capture_output=True)

    vault = EvidenceVault(repos={"line-repo": str(repo_dir)}, resume_text="", job_description_text="", build_texts={})
    assert vault.add_code("line-repo", "tricky.txt", 1, 1) is not None
    assert vault.add_code("line-repo", "tricky.txt", 1, 2) is None
