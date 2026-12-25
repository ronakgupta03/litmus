from __future__ import annotations

import ast
import json
import os
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field

from litmus.evidence import EvidenceVault
from litmus.forensics.doc_parser import CandidateIdentity
from litmus.forensics.injection_guard import InjectionHit, scan_text

_LANG_BY_EXT: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".jsx": "javascript",
    ".java": "java",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".h": "cpp",
    ".c": "c",
    ".go": "go",
    ".rs": "rust",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".sql": "sql",
    ".sh": "shell",
}

_BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip", ".tar", ".gz",
    ".jar", ".class", ".o", ".so", ".a", ".exe", ".bin", ".woff", ".woff2", ".ttf",
}

_UNCHECKED_TODO_RE = re.compile(r"^\s*[-*]\s*\[\s\]\s+(.+?)\s*$")
_COPYRIGHT_RE = re.compile(
    r"^\s*copyright\s*(?:\(c\)|©)?\s*\d{4}(?:\s*-\s*\d{4})?\s+(.+?)\s*$",
    re.IGNORECASE,
)
_CHAPTER_MARKER_RE = re.compile(
    r"(?://\s*chapter\s+\d+|/\*\s*chapter\s+\d+|#\s*chapter\s+\d+|"
    r"^##\s+exercises\b|\bsolutions?\s+are\s+on\b)",
    re.IGNORECASE,
)

# Multi-language symbol extraction patterns (used for non-Python files; Python uses stdlib ast)
_JS_SYMBOL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
    r"(?:(class)\s+([A-Za-z_$][\w$]*)|(function)\s+([A-Za-z_$][\w$]*)|"
    r"(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>)"
)
_JAVA_SYMBOL_RE = re.compile(
    r"^\s*(?:public|private|protected)?\s*(?:static\s+)?(?:final\s+)?"
    r"(?:(class|interface|enum|record)\s+([A-Za-z_][\w]*)|"
    r"(?:[A-Za-z_][\w<>, \[\]]+?)\s+([a-z][A-Za-z0-9_]*)\s*\([^;]*\)\s*(?:throws\s+[^{]+)?\{)"
)
_CPP_SYMBOL_RE = re.compile(
    r"^\s*(?:(class|struct)\s+([A-Za-z_][\w]*)\b|"
    r"(?:[\w:<>&*\s]+?)\s+([A-Za-z_][\w:]*)\s*\([^;]*\)\s*(?:const\s*)?\{)"
)
_CPP_KEYWORDS = {"if", "for", "while", "switch", "catch", "else", "return"}

# General technology detectors (checked against actual code/manifests, NOT README aspirational prose)
_CODE_TECH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sqlite", re.compile(r"\b(?:sqlite3|sqlite)\b", re.IGNORECASE)),
    ("sql", re.compile(r"\b(?:SELECT\s+.+\s+FROM|CREATE\s+TABLE|INSERT\s+INTO|sqlite3|psycopg2|sqlalchemy|pg\.Pool)\b", re.IGNORECASE)),
    ("postgres", re.compile(r"\b(?:psycopg2?|asyncpg|postgresql|postgres)\b", re.IGNORECASE)),
    ("redis", re.compile(r"\b(?:import\s+redis|from\s+redis|createClient\(|ioredis|redis://)\b", re.IGNORECASE)),
    ("jwt", re.compile(r"\b(?:pyjwt|import\s+jwt|from\s+jwt|jsonwebtoken|jwt\.sign|jwt\.verify|jwt\.encode|jwt\.decode)\b", re.IGNORECASE)),
    ("rest", re.compile(r"\b(?:HTTPServer|ThreadingHTTPServer|BaseHTTPRequestHandler|HttpServer\.create|http\.createServer|fastapi|flask|express|do_GET|do_POST)\b")),
    ("http", re.compile(r"\b(?:HTTPServer|HttpServer|http\.createServer|fetch\(|XMLHttpRequest|urllib\.request|requests\.)\b")),
    ("kubernetes", re.compile(r"\b(?:apiVersion:\s*(?:apps/v1|v1)|kind:\s*(?:Deployment|Service|Ingress|Pod))\b")),
    ("async", re.compile(r"\b(?:async\s+def|async\s+function|await\s+|new\s+Promise)\b")),
    ("canvas", re.compile(r"\b(?:getContext\s*\(\s*['\"]2d['\"]|requestAnimationFrame)\b")),
    ("wal", re.compile(r"\b(?:fsync|fdatasync|write-?ahead|wal)\b", re.IGNORECASE)),
    ("concurrency", re.compile(r"\b(?:ThreadingHTTPServer|Executors\.newFixedThreadPool|synchronized|std::mutex|threading\.Lock)\b")),
)


@dataclass(frozen=True)
class CodeSymbol:
    repo: str
    path: str
    kind: str
    name: str
    start_line: int
    end_line: int
    signature: str
    evidence_id: str | None


@dataclass(frozen=True)
class UncheckedTodo:
    repo: str
    path: str
    line_number: int
    text: str
    evidence_id: str | None


@dataclass(frozen=True)
class ThirdPartyMarker:
    repo: str
    path: str
    line_number: int
    kind: str
    text: str
    evidence_id: str | None


@dataclass(frozen=True)
class CodeChunk:
    repo: str
    path: str
    start_line: int
    end_line: int
    text: str
    symbols: tuple[str, ...]
    evidence_id: str | None


@dataclass(frozen=True)
class CodeIndexReport:
    repo: str
    files: list[str]
    languages: dict[str, int]
    primary_language: str
    total_code_lines: int
    source_files: list[str]
    test_files: list[str]
    untested_source_files: list[str]
    detected_technologies: set[str]
    symbols: list[CodeSymbol]
    unchecked_todos: list[UncheckedTodo]
    third_party_markers: list[ThirdPartyMarker]
    file_injections: list[tuple[str, InjectionHit, str | None]]
    chunks: list[CodeChunk]
    evidence_ids: dict[str, list[str]] = field(default_factory=dict)


def _list_main_files(repo_path: str) -> list[str]:
    cmd = ["git", "-c", "safe.directory=*", "-C", repo_path, "ls-tree", "-r", "-z", "main"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if res.returncode != 0:
        return []
    paths: list[str] = []
    for entry in res.stdout.split(b"\0"):
        if not entry:
            continue
        meta, _tab, name_b = entry.partition(b"\t")
        parts = meta.split(b" ")
        if not parts:
            continue
        mode = parts[0].decode("ascii", "replace")
        if mode not in ("100644", "100755"):
            continue
        paths.append(name_b.decode("utf-8", "replace"))
    return sorted(paths)


def _is_test_file(path: str) -> bool:
    low = path.lower()
    base = os.path.basename(low)
    parts = set(low.split("/"))
    if parts & {"test", "tests", "__tests__", "spec"}:
        return True
    return (
        base.startswith("test_")
        or base.endswith("_test.py")
        or base.endswith(".test.js")
        or base.endswith(".spec.js")
        or base.endswith(".test.ts")
        or base.endswith("test.java")
        or base.endswith("tests.java")
        or base.endswith("_test.cpp")
        or base.endswith("_test.c")
    )


def _norm_tokens(text: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-z0-9]+", text.lower()) if len(tok) >= 3}


def _matches_identity(text: str, identity: CandidateIdentity) -> bool:
    cand_tokens = _norm_tokens(identity.full_name)
    for h in identity.handles:
        cand_tokens |= _norm_tokens(h)
    for e in identity.emails:
        cand_tokens |= _norm_tokens(e.split("@", 1)[0])
    if not cand_tokens:
        return True
    return bool(cand_tokens & _norm_tokens(text))


def _extract_python_symbols(repo: str, path: str, lines: list[str], vault: EvidenceVault) -> list[CodeSymbol]:
    source = "\n".join(lines)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    found: list[CodeSymbol] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            start = getattr(node, "lineno", 1)
            end = getattr(node, "end_lineno", start) or start
            end = min(max(end, start), len(lines))
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            sig = lines[start - 1].strip()[:120]
            eid = vault.add_code(repo, path, start, min(end, start + 25), label=f"{repo}:{path}:{start} {kind} {node.name}")
            found.append(
                CodeSymbol(
                    repo=repo,
                    path=path,
                    kind=kind,
                    name=node.name,
                    start_line=start,
                    end_line=end,
                    signature=sig,
                    evidence_id=eid,
                )
            )
    found.sort(key=lambda s: (s.start_line, s.name))
    return found


def _extract_regex_symbols(
    repo: str, path: str, lang: str, lines: list[str], vault: EvidenceVault
) -> list[CodeSymbol]:
    pattern = {
        "javascript": _JS_SYMBOL_RE,
        "typescript": _JS_SYMBOL_RE,
        "java": _JAVA_SYMBOL_RE,
        "cpp": _CPP_SYMBOL_RE,
        "c": _CPP_SYMBOL_RE,
    }.get(lang)
    if pattern is None:
        return []

    found: list[CodeSymbol] = []
    for idx, line in enumerate(lines, start=1):
        m = pattern.match(line)
        if not m:
            continue
        groups = [g for g in m.groups() if g]
        if not groups:
            continue
        if groups[0] in ("class", "struct", "interface", "enum", "record", "function") and len(groups) >= 2:
            kind = "class" if groups[0] != "function" else "function"
            name = groups[1]
        else:
            kind = "function"
            name = groups[-1]
        if name in _CPP_KEYWORDS:
            continue
        end = min(len(lines), idx + 15)
        eid = vault.add_code(repo, path, idx, end, label=f"{repo}:{path}:{idx} {kind} {name}")
        found.append(
            CodeSymbol(
                repo=repo,
                path=path,
                kind=kind,
                name=name,
                start_line=idx,
                end_line=end,
                signature=line.strip()[:120],
                evidence_id=eid,
            )
        )
    return found


def _chunk_file(
    repo: str,
    path: str,
    lines: list[str],
    symbols: list[CodeSymbol],
    vault: EvidenceVault,
    window: int = 35,
    stride: int = 25,
) -> list[CodeChunk]:
    if not lines:
        return []
    chunks: list[CodeChunk] = []
    n = len(lines)
    start = 1
    while start <= n:
        end = min(n, start + window - 1)
        chunk_text = "\n".join(lines[start - 1 : end])
        sym_names = tuple(
            sorted({s.name for s in symbols if not (s.end_line < start or s.start_line > end)})
        )
        eid = vault.add_code(
            repo,
            path,
            start,
            end,
            label=f"{repo}:{path}:{start}-{end}",
            snippet=chunk_text[:360],
        )
        chunks.append(
            CodeChunk(
                repo=repo,
                path=path,
                start_line=start,
                end_line=end,
                text=chunk_text,
                symbols=sym_names,
                evidence_id=eid,
            )
        )
        if end >= n:
            break
        start += stride
    return chunks


def index_repository(
    repo_name: str,
    repo_path: str,
    identity: CandidateIdentity,
    vault: EvidenceVault,
) -> CodeIndexReport:
    """Deterministically index code structure, tech stack, TODOs, third-party markers, and chunks."""
    all_files = _list_main_files(repo_path)
    languages: dict[str, int] = defaultdict(int)
    source_files: list[str] = []
    test_files: list[str] = []
    detected_tech: set[str] = set()
    symbols: list[CodeSymbol] = []
    unchecked_todos: list[UncheckedTodo] = []
    third_party_markers: list[ThirdPartyMarker] = []
    file_injections: list[tuple[str, InjectionHit, str | None]] = []
    chunks: list[CodeChunk] = []

    test_corpus_parts: list[str] = []

    for path in all_files:
        ext = os.path.splitext(path)[1].lower()
        base_low = os.path.basename(path).lower()
        if ext in _BINARY_EXTS:
            continue

        lines = vault.read_repo_file_lines(repo_name, path)
        if not lines:
            continue
        full_text = "\n".join(lines)

        # 1. File-level prompt injection scan across ALL text/code/docs
        for hit in scan_text(full_text, source_kind="code", location=f"{repo_name}:{path}"):
            eid = vault.add_code(
                repo_name,
                path,
                hit.line_number,
                hit.line_number,
                label=f"{repo_name}:{path}:{hit.line_number} prompt injection ({hit.pattern_name})",
            )
            file_injections.append((path, hit, eid))

        # 2. Markdown README / doc unchecked TODOs & chapter markers
        if ext in (".md", ".rst", ".txt") or base_low.startswith("readme"):
            for idx, line in enumerate(lines, start=1):
                tm = _UNCHECKED_TODO_RE.match(line)
                if tm:
                    eid = vault.add_code(
                        repo_name,
                        path,
                        idx,
                        idx,
                        label=f"{repo_name}:{path}:{idx} unchecked TODO",
                    )
                    unchecked_todos.append(
                        UncheckedTodo(
                            repo=repo_name,
                            path=path,
                            line_number=idx,
                            text=tm.group(1).strip(),
                            evidence_id=eid,
                        )
                    )
                if _CHAPTER_MARKER_RE.search(line):
                    eid = vault.add_code(
                        repo_name,
                        path,
                        idx,
                        idx,
                        label=f"{repo_name}:{path}:{idx} tutorial/exercise marker",
                    )
                    third_party_markers.append(
                        ThirdPartyMarker(
                            repo=repo_name,
                            path=path,
                            line_number=idx,
                            kind="chapter_marker",
                            text=line.strip()[:160],
                            evidence_id=eid,
                        )
                    )

        # 3. Third-party LICENSE copyright check
        if base_low in ("license", "license.txt", "license.md"):
            for idx, line in enumerate(lines, start=1):
                cm = _COPYRIGHT_RE.search(line)
                if cm:
                    holder = cm.group(1).strip()
                    if holder and not _matches_identity(holder, identity):
                        eid = vault.add_code(
                            repo_name,
                            path,
                            idx,
                            idx,
                            label=f"{repo_name}:{path}:{idx} third-party copyright",
                        )
                        third_party_markers.append(
                            ThirdPartyMarker(
                                repo=repo_name,
                                path=path,
                                line_number=idx,
                                kind="license_copyright",
                                text=line.strip()[:160],
                                evidence_id=eid,
                            )
                        )

        # 4. package.json manifest author / name mismatch
        if base_low == "package.json":
            detected_tech.add("node")
            try:
                pkg = json.loads(full_text)
            except json.JSONDecodeError:
                pkg = {}
            if isinstance(pkg, dict):
                pkg_author = pkg.get("author")
                author_str = pkg_author.get("name", "") if isinstance(pkg_author, dict) else str(pkg_author or "")
                if author_str.strip() and not _matches_identity(author_str, identity):
                    line_no = next((i for i, l in enumerate(lines, 1) if '"author"' in l), 1)
                    eid = vault.add_code(
                        repo_name, path, line_no, line_no, label=f"{repo_name}:package.json third-party author"
                    )
                    third_party_markers.append(
                        ThirdPartyMarker(
                            repo=repo_name,
                            path=path,
                            line_number=line_no,
                            kind="manifest_author",
                            text=f"author={author_str.strip()}"[:160],
                            evidence_id=eid,
                        )
                    )
                pkg_name = str(pkg.get("name", "")).strip()
                repo_toks = _norm_tokens(repo_name)
                pkg_toks = _norm_tokens(pkg_name)
                if pkg_name and repo_toks and pkg_toks and not (repo_toks & pkg_toks):
                    line_no = next((i for i, l in enumerate(lines, 1) if '"name"' in l), 1)
                    eid = vault.add_code(
                        repo_name, path, line_no, line_no, label=f"{repo_name}:package.json name mismatch"
                    )
                    third_party_markers.append(
                        ThirdPartyMarker(
                            repo=repo_name,
                            path=path,
                            line_number=line_no,
                            kind="manifest_name_mismatch",
                            text=f"package name '{pkg_name}' != repo '{repo_name}'"[:160],
                            evidence_id=eid,
                        )
                    )

        # 5. Dockerfile / Kubernetes manifests
        if base_low == "dockerfile" or base_low.startswith("dockerfile."):
            detected_tech.add("docker")
        if ext in (".yaml", ".yml") and re.search(r"kind:\s*(Deployment|Service|Ingress|Pod)\b", full_text):
            detected_tech.add("kubernetes")

        # 6. Code language & structural symbol extraction
        lang = _LANG_BY_EXT.get(ext)
        file_syms: list[CodeSymbol] = []
        if lang is not None:
            languages[lang] += len(lines)
            detected_tech.add(lang)
            if lang == "javascript":
                detected_tech.add("js")
            if lang == "cpp":
                detected_tech.add("c++")

            if _is_test_file(path):
                test_files.append(path)
                test_corpus_parts.append(full_text)
            else:
                source_files.append(path)

            # Check code-only tech patterns (excludes README/docs so aspirational text never triggers!)
            for tech_tag, pat in _CODE_TECH_PATTERNS:
                if pat.search(full_text):
                    detected_tech.add(tech_tag)

            # Scan code comments for tutorial chapter markers
            for idx, line in enumerate(lines, start=1):
                if _CHAPTER_MARKER_RE.search(line):
                    eid = vault.add_code(
                        repo_name, path, idx, idx, label=f"{repo_name}:{path}:{idx} chapter comment"
                    )
                    third_party_markers.append(
                        ThirdPartyMarker(
                            repo=repo_name,
                            path=path,
                            line_number=idx,
                            kind="chapter_marker",
                            text=line.strip()[:160],
                            evidence_id=eid,
                        )
                    )
                    break  # Keep signal concise per file

            if lang == "python":
                file_syms = _extract_python_symbols(repo_name, path, lines, vault)
            else:
                file_syms = _extract_regex_symbols(repo_name, path, lang, lines, vault)
            symbols.extend(file_syms)

        # 7. Chunk all code, docs, and key manifests for BM25 retrieval
        if lang is not None or ext in (".md", ".json", ".toml", ".yml", ".yaml") or base_low in ("dockerfile", "makefile", "license"):
            chunks.extend(_chunk_file(repo_name, path, lines, file_syms, vault))

    # 8. Determine untested source files (source stems not referenced in any test file)
    test_corpus_lower = "\n".join(test_corpus_parts).lower()
    untested: list[str] = []
    for sf in source_files:
        ext = os.path.splitext(sf)[1].lower()
        if ext in (".html", ".css", ".h", ".hpp", ".sql"):
            continue
        stem = os.path.splitext(os.path.basename(sf))[0].lower()
        if stem in ("__init__", "main", "demo", "index"):
            continue
        if not test_files or not re.search(rf"\b{re.escape(stem)}\b", test_corpus_lower):
            untested.append(sf)

    primary_language = (
        sorted(languages.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        if languages
        else "unknown"
    )
    total_code_lines = sum(languages.values())

    ev_map: dict[str, list[str]] = {
        "todos": [t.evidence_id for t in unchecked_todos if t.evidence_id],
        "third_party": [m.evidence_id for m in third_party_markers if m.evidence_id],
        "file_injections": [eid for _, _, eid in file_injections if eid],
    }

    return CodeIndexReport(
        repo=repo_name,
        files=all_files,
        languages=dict(sorted(languages.items())),
        primary_language=primary_language,
        total_code_lines=total_code_lines,
        source_files=source_files,
        test_files=test_files,
        untested_source_files=untested,
        detected_technologies=detected_tech,
        symbols=symbols,
        unchecked_todos=unchecked_todos,
        third_party_markers=third_party_markers,
        file_injections=file_injections,
        chunks=chunks,
        evidence_ids=ev_map,
    )
