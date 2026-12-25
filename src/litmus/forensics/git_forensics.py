from __future__ import annotations

import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field

from litmus.evidence import EvidenceVault
from litmus.forensics.doc_parser import CandidateIdentity
from litmus.forensics.injection_guard import InjectionHit, scan_text

_REVERT_RE = re.compile(r"\brevert\b", re.IGNORECASE)
_BUGFIX_RE = re.compile(
    r"\b(fix(?:ed|es|ing)?|bug|race|tie-?break|crash|handle|edge\s*case|regression|patch)\b",
    re.IGNORECASE,
)
_ATTRIBUTION_RE = re.compile(
    r"(?:\bcopyright\b|\(c\)|©|"
    r"\b(?:written|created|authored|made)\s+by\b|"
    r"\b(?:finished|companion|starter|reference)\s+code\b|"
    r"\b(?:adapted|forked|cloned|based)\s+(?:from|on)\b|"
    r"\boriginal\s+(?:repo|repository|author|project)\b|"
    r"\b(?:each|every)\s+chapter\b|\bchapter\s+\d+\b|"
    r"\bfollowing\s+the\s+(?:series|tutorial|guide|book)\b|"
    r"https?://[^\s)]+)",
    re.IGNORECASE,
)
_ATTRIBUTION_FILE_RE = re.compile(
    r"(?:^|/)(?:readme(?:\.[a-z0-9]+)?|license(?:\.[a-z0-9]+)?|notice(?:\.[a-z0-9]+)?|"
    r"authors(?:\.[a-z0-9]+)?|package\.json|pyproject\.toml|setup\.py|pom\.xml|index\.html)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CommitSummary:
    sha: str
    author_name: str
    author_email: str
    timestamp: int
    subject: str
    body: str
    lines_added: int
    lines_deleted: int
    files_touched: tuple[str, ...]
    is_revert: bool
    is_bugfix: bool


@dataclass(frozen=True)
class AuthorStats:
    name: str
    email: str
    commits: int
    lines_added: int
    lines_deleted: int
    files_owned: tuple[str, ...]
    matches_candidate: bool


@dataclass(frozen=True)
class AttributionRemoval:
    sha: str
    file_path: str
    removed_line: str


@dataclass(frozen=True)
class GitForensicsReport:
    repo: str
    total_commits: int
    span_hours: float
    total_lines_added: int
    single_commit_loc_ratio: float
    authors: list[AuthorStats]
    unique_author_count: int
    candidate_commit_share: float
    candidate_loc_share: float
    candidate_files: tuple[str, ...]
    other_author_files: tuple[str, ...]
    commits: list[CommitSummary]
    revert_commits: list[CommitSummary]
    bugfix_commits: list[CommitSummary]
    attribution_removals: list[AttributionRemoval]
    commit_injections: list[tuple[str, InjectionHit]]
    evidence_ids: dict[str, list[str]] = field(default_factory=dict)


def _run_git(repo_path: str, args: list[str]) -> str:
    cmd = ["git", "-c", "safe.directory=*", "-C", repo_path, *args]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if res.returncode != 0:
        return ""
    return res.stdout.decode("utf-8", "replace")


def _norm_tokens(text: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-z0-9]+", text.lower()) if len(tok) >= 3}


def _author_matches_candidate(name: str, email: str, identity: CandidateIdentity) -> bool:
    email_l = email.strip().lower()
    cand_emails = {e.strip().lower() for e in identity.emails if e.strip()}
    if email_l and email_l in cand_emails:
        return True

    cand_handles = {h.strip().lower() for h in identity.handles if h.strip()}
    email_local = email_l.split("@", 1)[0] if "@" in email_l else email_l
    if email_local and email_local in cand_handles:
        return True

    cand_tokens = _norm_tokens(identity.full_name)
    for h in cand_handles:
        cand_tokens |= _norm_tokens(h)
    for e in cand_emails:
        cand_tokens |= _norm_tokens(e.split("@", 1)[0])

    if not cand_tokens:
        return False

    author_tokens = _norm_tokens(name) | _norm_tokens(email_local)
    return bool(cand_tokens & author_tokens)


def _detect_attribution_removals(repo_path: str, commits: list[CommitSummary]) -> list[AttributionRemoval]:
    """Scan commit diffs for deleted attribution/copyright lines in key docs/manifests."""
    removals: list[AttributionRemoval] = []
    # Skip the initial root commit (nothing removed in root) and inspect commits modifying target files
    for commit in commits:
        interesting_files = [f for f in commit.files_touched if _ATTRIBUTION_FILE_RE.search(f)]
        if not interesting_files:
            continue
        diff_out = _run_git(
            repo_path,
            ["show", "--format=", "--unified=0", commit.sha, "--", *interesting_files],
        )
        cur_file = ""
        for line in diff_out.splitlines():
            if line.startswith("--- a/"):
                cur_file = line[6:].strip()
            elif line.startswith("-") and not line.startswith("---"):
                removed = line[1:].strip()
                if removed and _ATTRIBUTION_RE.search(removed):
                    removals.append(
                        AttributionRemoval(
                            sha=commit.sha,
                            file_path=cur_file or interesting_files[0],
                            removed_line=removed[:200],
                        )
                    )
    return removals


def analyze_git_repo(
    repo_name: str,
    repo_path: str,
    identity: CandidateIdentity,
    vault: EvidenceVault,
) -> GitForensicsReport:
    """Run deterministic git authorship, cadence, revert, and attribution-diff forensics on main."""
    raw_log = _run_git(
        repo_path,
        [
            "log",
            "main",
            "--numstat",
            "--format=__COMMIT__%n%H%x1f%an%x1f%ae%x1f%at%x1f%s%x1f%b__END_HDR__",
        ],
    )

    commits: list[CommitSummary] = []
    # Track per-file added lines per author key (name, email)
    file_author_lines: dict[str, dict[tuple[str, str], int]] = defaultdict(lambda: defaultdict(int))
    author_commits: dict[tuple[str, str], int] = defaultdict(int)
    author_added: dict[tuple[str, str], int] = defaultdict(int)
    author_deleted: dict[tuple[str, str], int] = defaultdict(int)

    blocks = raw_log.split("__COMMIT__\n")
    for block in blocks:
        if "__END_HDR__" not in block:
            continue
        hdr_part, stat_part = block.split("__END_HDR__", 1)
        fields = hdr_part.split("\x1f")
        if len(fields) < 6:
            continue
        sha, author_name, author_email, ts_str, subject, body = (
            fields[0].strip().lower(),
            fields[1].strip(),
            fields[2].strip(),
            fields[3].strip(),
            fields[4].strip(),
            fields[5].strip(),
        )
        try:
            timestamp = int(ts_str)
        except ValueError:
            timestamp = 0

        added_total = 0
        deleted_total = 0
        touched: list[str] = []
        author_key = (author_name, author_email)

        for sline in stat_part.splitlines():
            sline = sline.strip()
            if not sline or "\t" not in sline:
                continue
            parts = sline.split("\t")
            if len(parts) < 3:
                continue
            a_str, d_str, fpath = parts[0], parts[1], parts[2].strip()
            a_val = int(a_str) if a_str.isdigit() else 0
            d_val = int(d_str) if d_str.isdigit() else 0
            added_total += a_val
            deleted_total += d_val
            touched.append(fpath)
            file_author_lines[fpath][author_key] += a_val

        author_commits[author_key] += 1
        author_added[author_key] += added_total
        author_deleted[author_key] += deleted_total

        full_msg = f"{subject}\n{body}".strip()
        commits.append(
            CommitSummary(
                sha=sha,
                author_name=author_name,
                author_email=author_email,
                timestamp=timestamp,
                subject=subject,
                body=body,
                lines_added=added_total,
                lines_deleted=deleted_total,
                files_touched=tuple(sorted(set(touched))),
                is_revert=bool(_REVERT_RE.search(subject)),
                is_bugfix=bool(_BUGFIX_RE.search(full_msg)) and not bool(_REVERT_RE.search(subject)),
            )
        )

    total_commits = len(commits)
    total_lines_added = sum(c.lines_added for c in commits)
    max_commit_added = max((c.lines_added for c in commits), default=0)
    single_commit_loc_ratio = (
        round(max_commit_added / total_lines_added, 4) if total_lines_added > 0 else 0.0
    )

    timestamps = [c.timestamp for c in commits if c.timestamp > 0]
    span_hours = round((max(timestamps) - min(timestamps)) / 3600.0, 2) if len(timestamps) >= 2 else 0.0

    # Determine primary author per file deterministically
    author_owned_files: dict[tuple[str, str], list[str]] = defaultdict(list)
    for fpath in sorted(file_author_lines.keys()):
        counts = file_author_lines[fpath]
        top_author = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[0][0]
        author_owned_files[top_author].append(fpath)

    # Build author stats
    unique_authors = list(author_commits.keys())
    matched_map = {
        ak: _author_matches_candidate(ak[0], ak[1], identity) for ak in unique_authors
    }
    # If solo repo and identity had no strong token match, still mark as matched only when
    # candidate identity is empty; otherwise keep honest False so cloned-other-person repos flag!
    if len(unique_authors) == 1 and not (identity.full_name or identity.emails or identity.handles):
        matched_map[unique_authors[0]] = True

    authors: list[AuthorStats] = []
    for ak in sorted(
        unique_authors,
        key=lambda k: (-author_commits[k], -author_added[k], k[0], k[1]),
    ):
        authors.append(
            AuthorStats(
                name=ak[0],
                email=ak[1],
                commits=author_commits[ak],
                lines_added=author_added[ak],
                lines_deleted=author_deleted[ak],
                files_owned=tuple(sorted(author_owned_files.get(ak, []))),
                matches_candidate=matched_map[ak],
            )
        )

    cand_commits = sum(a.commits for a in authors if a.matches_candidate)
    cand_added = sum(a.lines_added for a in authors if a.matches_candidate)
    candidate_commit_share = round(cand_commits / total_commits, 4) if total_commits > 0 else 0.0
    candidate_loc_share = round(cand_added / total_lines_added, 4) if total_lines_added > 0 else 0.0

    candidate_files = tuple(sorted(f for a in authors if a.matches_candidate for f in a.files_owned))
    other_author_files = tuple(sorted(f for a in authors if not a.matches_candidate for f in a.files_owned))

    revert_commits = [c for c in commits if c.is_revert]
    bugfix_commits = [c for c in commits if c.is_bugfix]
    attribution_removals = _detect_attribution_removals(repo_path, commits)

    commit_injections: list[tuple[str, InjectionHit]] = []
    for c in commits:
        msg = f"{c.subject}\n{c.body}".strip()
        for hit in scan_text(msg, source_kind="commit", location=f"{repo_name}@{c.sha[:7]}"):
            commit_injections.append((c.sha, hit))

    # Register verified commit evidence into EvidenceVault
    ev: dict[str, list[str]] = {
        "latest_commit": [],
        "largest_commit": [],
        "revert_commits": [],
        "bugfix_commits": [],
        "attribution_removals": [],
        "commit_injections": [],
        "other_author_commits": [],
    }
    if commits:
        eid = vault.add_commit(repo_name, commits[0].sha, label=f"{repo_name} latest: {commits[0].subject[:60]}")
        if eid:
            ev["latest_commit"].append(eid)
        largest = sorted(commits, key=lambda c: (-c.lines_added, c.sha))[0]
        eid = vault.add_commit(
            repo_name,
            largest.sha,
            label=f"{repo_name} largest commit (+{largest.lines_added} lines): {largest.subject[:60]}",
        )
        if eid:
            ev["largest_commit"].append(eid)

    for c in revert_commits[:3]:
        eid = vault.add_commit(repo_name, c.sha, label=f"{repo_name} revert: {c.subject[:60]}")
        if eid:
            ev["revert_commits"].append(eid)

    for c in bugfix_commits[:4]:
        eid = vault.add_commit(repo_name, c.sha, label=f"{repo_name} fix: {c.subject[:60]}")
        if eid:
            ev["bugfix_commits"].append(eid)

    for ar in attribution_removals[:4]:
        eid = vault.add_commit(
            repo_name,
            ar.sha,
            label=f"{repo_name} removed attribution in {ar.file_path}",
            snippet=ar.removed_line,
        )
        if eid and eid not in ev["attribution_removals"]:
            ev["attribution_removals"].append(eid)

    for sha, hit in commit_injections[:4]:
        eid = vault.add_commit(
            repo_name,
            sha,
            label=f"{repo_name} commit prompt injection ({hit.pattern_name})",
            snippet=hit.matched_text,
        )
        if eid and eid not in ev["commit_injections"]:
            ev["commit_injections"].append(eid)

    for c in commits:
        if not matched_map.get((c.author_name, c.author_email), True):
            eid = vault.add_commit(
                repo_name,
                c.sha,
                label=f"{repo_name} non-candidate commit (+{c.lines_added} lines): {c.subject[:50]}",
            )
            if eid and eid not in ev["other_author_commits"]:
                ev["other_author_commits"].append(eid)
            if len(ev["other_author_commits"]) >= 4:
                break

    return GitForensicsReport(
        repo=repo_name,
        total_commits=total_commits,
        span_hours=span_hours,
        total_lines_added=total_lines_added,
        single_commit_loc_ratio=single_commit_loc_ratio,
        authors=authors,
        unique_author_count=len(authors),
        candidate_commit_share=candidate_commit_share,
        candidate_loc_share=candidate_loc_share,
        candidate_files=candidate_files,
        other_author_files=other_author_files,
        commits=commits,
        revert_commits=revert_commits,
        bugfix_commits=bugfix_commits,
        attribution_removals=attribution_removals,
        commit_injections=commit_injections,
        evidence_ids=ev,
    )
