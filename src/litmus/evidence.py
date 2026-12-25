from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from typing import Iterable

from litmus.schemas import (
    AnswerEvidence,
    BuildEvidence,
    CodeEvidence,
    CommitEvidence,
    EvidenceItem,
    JobDescriptionEvidence,
    ResumeEvidence,
)

_COMMIT_PATTERN = re.compile(r"[0-9a-f]{7,40}")
_SPACE_RUN = re.compile(r"[ \t\r\n]+")
_FILE_MODES = ("100644", "100755")
_MAX_PATH_BYTES = 4096


def normalize_quote(text: str) -> str:
    """Mirror harness/reference.py whitespace normalization exactly."""
    return _SPACE_RUN.sub(" ", text).strip(" ")


def _valid_repo_path(path: str) -> bool:
    try:
        encoded = path.encode("utf-8")
    except UnicodeError:
        return False
    if len(encoded) > _MAX_PATH_BYTES or "\0" in path or path.startswith("/"):
        return False
    segments = path.split("/")
    for seg in segments:
        if seg == "" or seg in (".", ".."):
            return False
    return True


def _read_utf8_file(path: str | None) -> str | None:
    if not path or not os.path.isfile(path):
        return None
    with open(path, "rb") as handle:
        return handle.read().decode("utf-8", "replace")


@dataclass(frozen=True)
class EvidenceEntry:
    eid: str
    item: EvidenceItem
    label: str
    snippet: str


class EvidenceVault:
    """Deterministic registry that pre-validates every citation against harness rules."""

    def __init__(
        self,
        repos: dict[str, str],
        resume_text: str,
        job_description_text: str,
        build_texts: dict[str, list[str]],
    ) -> None:
        self._repos = dict(repos)
        self._resume_raw = resume_text
        self._resume_norm = normalize_quote(resume_text)
        self._jd_raw = job_description_text
        self._jd_norm = normalize_quote(job_description_text)
        self._build_norms: dict[str, list[str]] = {
            repo: [normalize_quote(t) for t in texts]
            for repo, texts in build_texts.items()
        }
        self._answers_raw: dict[int, str] = {}
        self._answers_norm: dict[int, str] = {}

        # Caches for git main-branch blobs and verified commits
        self._file_lines_cache: dict[tuple[str, str], list[str] | None] = {}
        self._commit_cache: dict[tuple[str, str], str | None] = {}

        # Ordered deterministic storage + dedup index
        self._entries: dict[str, EvidenceEntry] = {}
        self._dedup: dict[str, str] = {}
        self._order: list[str] = []

    @classmethod
    def from_start_args(
        cls,
        resume: dict,
        repos: list[dict],
        job_description: dict,
        build_results: list[dict],
    ) -> "EvidenceVault":
        repo_map = {r["name"]: r["path"] for r in repos}
        resume_text = _read_utf8_file(resume.get("text_path")) or ""
        jd_text = _read_utf8_file(job_description.get("path")) or ""
        build_texts: dict[str, list[str]] = {}
        for br in build_results:
            texts: list[str] = []
            for key in ("build_log_path", "run_output_path"):
                content = _read_utf8_file(br.get(key))
                if content is not None:
                    texts.append(content)
            build_texts[br["repo"]] = texts
        return cls(
            repos=repo_map,
            resume_text=resume_text,
            job_description_text=jd_text,
            build_texts=build_texts,
        )

    def _run_git(self, repo: str, args: list[str]) -> subprocess.CompletedProcess[bytes]:
        repo_path = self._repos[repo]
        cmd = ["git", "-c", "safe.directory=*", "-C", repo_path, "--literal-pathspecs", *args]
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)

    def read_repo_file_lines(self, repo: str, path: str) -> list[str] | None:
        """Read regular file lines from branch main using exact harness b'\\n' splitting."""
        if repo not in self._repos or not _valid_repo_path(path):
            return None
        key = (repo, path)
        if key in self._file_lines_cache:
            return self._file_lines_cache[key]

        listed = self._run_git(repo, ["ls-tree", "-z", "main", "--", path])
        entry_path = path.encode("utf-8")
        match_meta: list[bytes] | None = None
        for entry in listed.stdout.split(b"\0"):
            if not entry:
                continue
            meta, _tab, name = entry.partition(b"\t")
            if name == entry_path:
                match_meta = meta.split(b" ")
                break

        if listed.returncode != 0 or match_meta is None:
            self._file_lines_cache[key] = None
            return None

        mode = match_meta[0].decode("ascii", "replace")
        if mode not in _FILE_MODES:
            self._file_lines_cache[key] = None
            return None

        blob = self._run_git(repo, ["cat-file", "blob", f"main:{path}"])
        if blob.returncode != 0:
            self._file_lines_cache[key] = None
            return None

        raw_lines = blob.stdout.split(b"\n")
        if raw_lines and raw_lines[-1] == b"":
            raw_lines.pop()
        decoded = [line.decode("utf-8", "replace") for line in raw_lines]
        self._file_lines_cache[key] = decoded
        return decoded

    def _resolve_commit(self, repo: str, commit: str) -> str | None:
        if repo not in self._repos or not isinstance(commit, str):
            return None
        if _COMMIT_PATTERN.fullmatch(commit) is None:
            return None
        key = (repo, commit)
        if key in self._commit_cache:
            return self._commit_cache[key]

        found = self._run_git(repo, ["rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}"])
        full = found.stdout.decode("ascii", "replace").strip()
        if found.returncode != 0 or _COMMIT_PATTERN.fullmatch(full) is None:
            self._commit_cache[key] = None
            return None

        reachable = self._run_git(repo, ["merge-base", "--is-ancestor", full, "main"])
        if reachable.returncode != 0:
            self._commit_cache[key] = None
            return None

        self._commit_cache[key] = full
        return full

    def _register(self, item: EvidenceItem, label: str, snippet: str) -> str:
        dedup_key = json.dumps(item.model_dump(mode="python"), sort_keys=True)
        existing = self._dedup.get(dedup_key)
        if existing is not None:
            return existing
        eid = f"E{len(self._order) + 1}"
        entry = EvidenceEntry(eid=eid, item=item, label=label.strip(), snippet=snippet.strip())
        self._entries[eid] = entry
        self._dedup[dedup_key] = eid
        self._order.append(eid)
        return eid

    def add_code(
        self,
        repo: str,
        path: str,
        start_line: int,
        end_line: int,
        label: str = "",
        snippet: str = "",
    ) -> str | None:
        if isinstance(start_line, bool) or isinstance(end_line, bool):
            return None
        if start_line < 1 or end_line < start_line:
            return None
        lines = self.read_repo_file_lines(repo, path)
        if not lines or end_line > len(lines):
            return None
        if not snippet:
            snippet = "\n".join(lines[start_line - 1 : min(end_line, start_line + 15)])[:400]
        item = CodeEvidence(repo=repo, path=path, start_line=start_line, end_line=end_line)
        return self._register(item, label or f"{repo}:{path}:{start_line}-{end_line}", snippet)

    def add_commit(self, repo: str, commit: str, label: str = "", snippet: str = "") -> str | None:
        full_sha = self._resolve_commit(repo, commit)
        if full_sha is None:
            return None
        item = CommitEvidence(repo=repo, commit=full_sha)
        return self._register(item, label or f"{repo}@{full_sha[:7]}", snippet)

    def add_build(self, repo: str, quote: str | None = None, label: str = "") -> str | None:
        if repo not in self._repos and repo not in self._build_norms:
            return None
        if quote is not None:
            nq = normalize_quote(quote)
            if not nq:
                return None
            sources = self._build_norms.get(repo, [])
            if not any(nq in src for src in sources):
                return None
            item = BuildEvidence(repo=repo, quote=nq)
            return self._register(item, label or f"{repo}:build", nq[:200])
        item = BuildEvidence(repo=repo)
        return self._register(item, label or f"{repo}:build_status", "")

    def add_resume(self, quote: str, label: str = "") -> str | None:
        nq = normalize_quote(quote)
        if not nq or nq not in self._resume_norm:
            return None
        item = ResumeEvidence(quote=nq)
        return self._register(item, label or "resume", nq[:200])

    def add_job_description(self, quote: str, label: str = "") -> str | None:
        nq = normalize_quote(quote)
        if not nq or nq not in self._jd_norm:
            return None
        item = JobDescriptionEvidence(quote=nq)
        return self._register(item, label or "job_description", nq[:200])

    def register_answer(self, turn: int, answer_text: str) -> None:
        self._answers_raw[turn] = answer_text
        self._answers_norm[turn] = normalize_quote(answer_text)

    def add_answer(self, turn: int, quote: str, label: str = "") -> str | None:
        ans_norm = self._answers_norm.get(turn, "")
        if not ans_norm:
            return None
        nq = normalize_quote(quote)
        if not nq or nq not in ans_norm:
            return None
        item = AnswerEvidence(turn=turn, quote=nq)
        return self._register(item, label or f"turn {turn} answer", nq[:200])

    def add_answer_excerpt(self, turn: int, max_chars: int = 160, label: str = "") -> str | None:
        ans_norm = self._answers_norm.get(turn, "")
        if not ans_norm:
            return None
        excerpt = ans_norm[:max_chars].strip()
        if not excerpt:
            return None
        return self.add_answer(turn, excerpt, label=label)

    def get(self, eid: str) -> EvidenceEntry | None:
        return self._entries.get(eid)

    def all_entries(self) -> list[EvidenceEntry]:
        return [self._entries[eid] for eid in self._order]

    def hydrate(self, eids: Iterable[str]) -> list[EvidenceItem]:
        seen: set[str] = set()
        items: list[EvidenceItem] = []
        for eid in eids:
            if eid in seen or eid not in self._entries:
                continue
            seen.add(eid)
            items.append(self._entries[eid].item)
        return items

    @staticmethod
    def has_repo_evidence(items: Iterable[EvidenceItem]) -> bool:
        return any(item.type in ("code", "commit", "build") for item in items)

    @staticmethod
    def has_answer_evidence(items: Iterable[EvidenceItem]) -> bool:
        return any(item.type == "answer" for item in items)

    def format_catalog(self, eids: Iterable[str] | None = None, max_items: int = 40) -> str:
        ids = list(eids) if eids is not None else list(self._order)
        lines: list[str] = []
        for eid in ids[:max_items]:
            entry = self._entries.get(eid)
            if entry is None:
                continue
            preview = entry.snippet.replace("\n", " ")[:140]
            if preview:
                lines.append(f"[{entry.eid}] ({entry.item.type}) {entry.label}: {preview}")
            else:
                lines.append(f"[{entry.eid}] ({entry.item.type}) {entry.label}")
        return "\n".join(lines)
