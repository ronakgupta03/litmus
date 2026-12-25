from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass
from typing import Literal

from litmus.evidence import EvidenceVault

BuildStatus = Literal["success", "failure", "unknown"]

_NPM_BANNER_RE = re.compile(r"^>\s+([A-Za-z0-9._/@-]+)@([0-9][^\s]*)\b")
_MISSING_FILE_RE = re.compile(
    r"(?:fatal error:\s*([^\s:]+):\s*No such file or directory|"
    r"No such file or directory:\s*['\"]?([^\s'\"]+)['\"]?|"
    r"Cannot find module\s+['\"]([^'\"]+)['\"]|"
    r"ModuleNotFoundError:\s*No module named\s+['\"]([^'\"]+)['\"])",
    re.IGNORECASE,
)
_ERROR_LINE_RE = re.compile(
    r"\b(?:fatal error|error:|failed|exception|traceback|assertionerror|cannot find|no such file)\b",
    re.IGNORECASE,
)

# Multi-language test runner summary extractors
_UNITTEST_RAN_RE = re.compile(r"\bRan\s+(\d+)\s+tests?\s+in\b")
_UNITTEST_FAIL_RE = re.compile(r"\bFAILED\s*\(([^)]+)\)")
_TAP_TESTS_RE = re.compile(r"^#\s+tests\s+(\d+)\b", re.IGNORECASE)
_TAP_PASS_RE = re.compile(r"^#\s+pass\s+(\d+)\b", re.IGNORECASE)
_TAP_FAIL_RE = re.compile(r"^#\s+fail\s+(\d+)\b", re.IGNORECASE)
_GENERIC_PASSED_RE = re.compile(r"\b(\d+)\s+passed\b", re.IGNORECASE)
_GENERIC_FAILED_RE = re.compile(r"\b(\d+)\s+failed\b", re.IGNORECASE)
_FRACTION_PASS_RE = re.compile(r"\b(\d+)\s*/\s*(\d+)\s+(?:tests?\s+)?(?:passed|checks?\s+passed)\b", re.IGNORECASE)


@dataclass(frozen=True)
class BuildForensicsReport:
    repo: str
    build_status: BuildStatus
    build_exit_code: int | None
    run_exit_code: int | None
    run_failed_despite_build_success: bool
    tests_passed: int | None
    tests_failed: int | None
    tests_total: int | None
    test_summary_quote: str | None
    runner_package_name: str | None
    error_lines: list[str]
    diagnosis: str | None
    evidence_ids: list[str]


def _read_text(path: str | None) -> str:
    if not path or not os.path.isfile(path):
        return ""
    with open(path, "rb") as handle:
        return handle.read().decode("utf-8", "replace")


def _diagnose_missing_file(repo: str, missing_file: str, vault: EvidenceVault) -> tuple[str | None, str | None]:
    """Check if a missing build file was accidentally excluded by .gitignore on main."""
    base = os.path.basename(missing_file)
    gi_lines = vault.read_repo_file_lines(repo, ".gitignore")
    if not gi_lines:
        return None, None
    for idx, raw_line in enumerate(gi_lines, start=1):
        pat = raw_line.strip()
        if not pat or pat.startswith("#") or pat.startswith("!"):
            continue
        clean_pat = pat.lstrip("/")
        if fnmatch.fnmatch(base, clean_pat) or fnmatch.fnmatch(missing_file, clean_pat):
            eid = vault.add_code(
                repo,
                ".gitignore",
                idx,
                idx,
                label=f"{repo}:.gitignore:{idx} matches missing file {base}",
            )
            diag = (
                f"Build failed due to missing file '{missing_file}', which matches "
                f".gitignore pattern '{pat}' (line {idx}) — likely an accidental commit omission, not fabrication."
            )
            return diag, eid
    return None, None


def analyze_build_result(build_result: dict, vault: EvidenceVault) -> BuildForensicsReport:
    """Parse build.log and run_output.txt into verified build/test signals and failure diagnosis."""
    repo = str(build_result["repo"])
    raw_status = build_result.get("status", "unknown")
    build_status: BuildStatus = raw_status if raw_status in ("success", "failure") else "unknown"
    build_exit = build_result.get("build_exit_code")
    run_exit = build_result.get("run_exit_code")
    run_failed = build_status == "success" and run_exit not in (None, 0)

    build_log = _read_text(build_result.get("build_log_path"))
    run_out = _read_text(build_result.get("run_output_path"))

    combined_lines = [ln.strip() for ln in (build_log.splitlines() + run_out.splitlines()) if ln.strip()]

    runner_pkg: str | None = None
    error_lines: list[str] = []
    missing_files: list[str] = []

    tests_total: int | None = None
    tests_passed: int | None = None
    tests_failed: int | None = None
    test_summary_quote: str | None = None

    for line in combined_lines:
        if runner_pkg is None:
            nm = _NPM_BANNER_RE.match(line)
            if nm:
                runner_pkg = nm.group(1)

        if _ERROR_LINE_RE.search(line) and line not in error_lines and len(error_lines) < 6:
            error_lines.append(line[:220])

        mf = _MISSING_FILE_RE.search(line)
        if mf:
            found = next((g for g in mf.groups() if g), None)
            if found and found not in missing_files:
                missing_files.append(found)

        # Test count parsing across Python unittest, Node TAP, Java/C++ custom runners
        um = _UNITTEST_RAN_RE.search(line)
        if um:
            tests_total = int(um.group(1))
            test_summary_quote = line

        uf = _UNITTEST_FAIL_RE.search(line)
        if uf:
            nums = [int(n) for n in re.findall(r"=\s*(\d+)", uf.group(1))]
            tests_failed = sum(nums) if nums else (tests_failed or 1)

        tm = _TAP_TESTS_RE.match(line)
        if tm:
            tests_total = int(tm.group(1))
            if test_summary_quote is None:
                test_summary_quote = line
        tp = _TAP_PASS_RE.match(line)
        if tp:
            tests_passed = int(tp.group(1))
            if test_summary_quote is None:
                test_summary_quote = line
        tf = _TAP_FAIL_RE.match(line)
        if tf:
            tests_failed = int(tf.group(1))

        fm = _FRACTION_PASS_RE.search(line)
        if fm and tests_total is None:
            tests_passed = int(fm.group(1))
            tests_total = int(fm.group(2))
            tests_failed = max(0, tests_total - tests_passed)
            test_summary_quote = line

        gp = _GENERIC_PASSED_RE.search(line)
        if gp and tests_passed is None:
            tests_passed = int(gp.group(1))
            if test_summary_quote is None:
                test_summary_quote = line
        gf = _GENERIC_FAILED_RE.search(line)
        if gf and tests_failed is None:
            tests_failed = int(gf.group(1))

    # Derive consistent totals when partial counts exist
    if tests_total is not None and tests_failed is None and build_status == "success" and not run_failed:
        tests_failed = 0
    if tests_total is not None and tests_passed is None and tests_failed is not None:
        tests_passed = max(0, tests_total - tests_failed)
    if tests_total is None and tests_passed is not None:
        tests_total = tests_passed + (tests_failed or 0)

    evidence_ids: list[str] = []
    # Always register overall build status as baseline evidence
    base_ev = vault.add_build(repo, label=f"{repo} build status={build_status}")
    if base_ev:
        evidence_ids.append(base_ev)

    if test_summary_quote:
        q_ev = vault.add_build(repo, quote=test_summary_quote, label=f"{repo} test summary")
        if q_ev and q_ev not in evidence_ids:
            evidence_ids.append(q_ev)

    if runner_pkg:
        for line in combined_lines:
            if runner_pkg in line:
                pkg_ev = vault.add_build(repo, quote=line, label=f"{repo} runner package banner")
                if pkg_ev and pkg_ev not in evidence_ids:
                    evidence_ids.append(pkg_ev)
                break

    for err in error_lines[:2]:
        e_ev = vault.add_build(repo, quote=err, label=f"{repo} build/run error")
        if e_ev and e_ev not in evidence_ids:
            evidence_ids.append(e_ev)

    diagnosis: str | None = None
    if build_status == "failure" and missing_files:
        for mf_name in missing_files:
            diag, gi_eid = _diagnose_missing_file(repo, mf_name, vault)
            if diag:
                diagnosis = diag
                if gi_eid and gi_eid not in evidence_ids:
                    evidence_ids.append(gi_eid)
                break
        if diagnosis is None:
            diagnosis = f"Build failed due to missing file/module '{missing_files[0]}'."
    elif run_failed:
        diagnosis = f"Build succeeded (exit 0) but run command exited with code {run_exit}."

    return BuildForensicsReport(
        repo=repo,
        build_status=build_status,
        build_exit_code=build_exit,
        run_exit_code=run_exit,
        run_failed_despite_build_success=run_failed,
        tests_passed=tests_passed,
        tests_failed=tests_failed,
        tests_total=tests_total,
        test_summary_quote=test_summary_quote,
        runner_package_name=runner_pkg,
        error_lines=error_lines,
        diagnosis=diagnosis,
        evidence_ids=evidence_ids,
    )
