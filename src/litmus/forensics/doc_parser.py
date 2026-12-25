from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlparse

Priority = Literal["must_have", "nice_to_have"]

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_REQ_SECTION_RE = re.compile(
    r"\b(requirements?|qualifications?|what\s+we(?:'re|\s+are)\s+looking\s+for|skills?)\b",
    re.IGNORECASE,
)
_MUST_HEADER_RE = re.compile(r"^(?:must[\s-]*have|required|essential)\s*:?\s*$", re.IGNORECASE)
_NICE_HEADER_RE = re.compile(
    r"^(?:nice[\s-]*to[\s-]*have|good[\s-]*to[\s-]*have|preferred|bonus|plus)\s*:?\s*$",
    re.IGNORECASE,
)
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.+?)\s*$")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(r"https?://[^\s|),]+")

_RESUME_SECTION_MAP = {
    "EDUCATION": "education",
    "ACADEMICS": "education",
    "SKILLS": "skills",
    "TECHNICAL SKILLS": "skills",
    "PROJECTS": "projects",
    "PERSONAL PROJECTS": "projects",
    "EXPERIENCE": "experience",
    "WORK EXPERIENCE": "experience",
    "INTERNSHIPS": "experience",
    "ACHIEVEMENTS": "achievements",
    "AWARDS": "achievements",
    "EXTRACURRICULAR": "achievements",
    "ACTIVITIES": "achievements",
    "CERTIFICATIONS": "certifications",
}


@dataclass(frozen=True)
class JDRequirement:
    requirement: str
    topic: str
    text: str
    priority: Priority
    raw_quote: str


@dataclass(frozen=True)
class ParsedJobDescription:
    role_title: str
    requirements: list[JDRequirement]


@dataclass(frozen=True)
class CandidateIdentity:
    """Isolated PII container: ONLY passed to git_forensics for author matching, never to LLM."""

    full_name: str
    emails: tuple[str, ...] = ()
    handles: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResumeProject:
    name: str
    header_line: str
    url: str | None
    repo_slug: str | None
    timeframe: str | None
    claims: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ParsedResume:
    identity: CandidateIdentity
    skills: list[str]
    projects: list[ResumeProject]
    redacted_text: str


def parse_job_description(md_text: str) -> ParsedJobDescription:
    """Extract concrete requirements from a Markdown JD, unfolding multiline bullets."""
    lines = md_text.splitlines()
    role_title = ""
    sections: list[tuple[str, list[str]]] = []
    current_heading = ""
    current_lines: list[str] = []

    for line in lines:
        m = _HEADING_RE.match(line)
        if m:
            level, title = len(m.group(1)), m.group(2).strip()
            if level == 1 and not role_title:
                role_title = title
            if current_heading or current_lines:
                sections.append((current_heading, current_lines))
            current_heading = title
            current_lines = []
        else:
            current_lines.append(line)
    if current_heading or current_lines:
        sections.append((current_heading, current_lines))

    req_sections = [body for heading, body in sections if _REQ_SECTION_RE.search(heading)]
    target_lines: list[str] = []
    if req_sections:
        for body in req_sections:
            target_lines.extend(body)
    else:
        target_lines = lines

    requirements: list[JDRequirement] = []
    priority: Priority = "must_have"
    raw_bullets: list[tuple[Priority, str, str]] = []  # (priority, raw_quote, clean_text)

    for line in target_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if _MUST_HEADER_RE.match(stripped):
            priority = "must_have"
            continue
        if _NICE_HEADER_RE.match(stripped):
            priority = "nice_to_have"
            continue

        bm = _BULLET_RE.match(line)
        if bm:
            body_text = bm.group(1).strip()
            raw_bullets.append((priority, stripped, body_text))
        elif raw_bullets and (line.startswith("  ") or line.startswith("\t")):
            prev_prio, prev_raw, prev_text = raw_bullets[-1]
            raw_bullets[-1] = (prev_prio, f"{prev_raw} {stripped}", f"{prev_text} {stripped}")

    for prio, raw_quote, body_text in raw_bullets:
        if ":" in body_text:
            left, right = body_text.split(":", 1)
            if 1 <= len(left.strip()) <= 48 and right.strip():
                topic = left.strip()
                req_label = f"{topic}: {right.strip()}"
            else:
                topic = body_text[:48].strip()
                req_label = body_text
        else:
            topic = body_text[:48].strip()
            req_label = body_text

        requirements.append(
            JDRequirement(
                requirement=req_label,
                topic=topic,
                text=body_text,
                priority=prio,
                raw_quote=raw_quote,
            )
        )

    return ParsedJobDescription(role_title=role_title or "Unknown Role", requirements=requirements)


def _extract_repo_slug(url: str) -> str | None:
    parsed = urlparse(url.strip())
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) >= 2:
        slug = parts[-1]
        if slug.endswith(".git"):
            slug = slug[:-4]
        return slug or None
    return None


def _extract_handle_from_url(url: str) -> str | None:
    parsed = urlparse(url.strip())
    parts = [p for p in parsed.path.split("/") if p]
    if parts:
        return parts[0]
    return None


def _clean_project_name(header_line: str) -> tuple[str, str | None]:
    timeframe: str | None = None
    main_part = header_line.strip()
    if "|" in main_part:
        left, right = main_part.rsplit("|", 1)
        main_part = left.strip()
        timeframe = right.strip() or None
    # Strip trailing description after " - " or " — " or " – "
    for sep in (" - ", " — ", " – ", ": "):
        if sep in main_part:
            candidate = main_part.split(sep, 1)[0].strip()
            if candidate:
                main_part = candidate
                break
    # Strip trailing parenthetical stack tag like "(Java)"
    main_part = re.sub(r"\s*\([^)]*\)\s*$", "", main_part).strip()
    return main_part or header_line.strip(), timeframe


def _detect_section(line: str) -> str | None:
    stripped = line.strip().rstrip(":").upper()
    return _RESUME_SECTION_MAP.get(stripped)


def parse_resume(resume_text: str) -> ParsedResume:
    """Parse resume projects/claims/skills while isolating and redacting all PII."""
    lines = [ln.rstrip("\r") for ln in resume_text.split("\n")]

    # Bucket lines by section; everything before the first known heading is the PII header.
    sections: dict[str, list[str]] = {"header": []}
    current_sec = "header"
    for line in lines:
        detected = _detect_section(line)
        if detected is not None:
            current_sec = detected
            sections.setdefault(current_sec, [])
            continue
        sections.setdefault(current_sec, []).append(line)

    # 1. Extract isolated identity (for git author matching ONLY)
    header_lines = [ln.strip() for ln in sections.get("header", []) if ln.strip()]
    full_name = header_lines[0] if header_lines else ""
    emails: list[str] = []
    handles: list[str] = []
    for ln in header_lines:
        for email in _EMAIL_RE.findall(ln):
            if email not in emails:
                emails.append(email)
            local = email.split("@", 1)[0]
            if local and local not in handles:
                handles.append(local)
        for url in _URL_RE.findall(ln):
            h = _extract_handle_from_url(url)
            if h and h not in handles:
                handles.append(h)

    # 2. Extract skills
    skills = [ln.strip() for ln in sections.get("skills", []) if ln.strip()]

    # 3. Extract projects & claims
    projects: list[ResumeProject] = []
    proj_lines = sections.get("projects", [])
    cur_header: str | None = None
    cur_url: str | None = None
    cur_claims: list[str] = []

    def _flush_project() -> None:
        nonlocal cur_header, cur_url, cur_claims
        if cur_header is None:
            return
        name, timeframe = _clean_project_name(cur_header)
        slug = _extract_repo_slug(cur_url) if cur_url else None
        if cur_url:
            h = _extract_handle_from_url(cur_url)
            if h and h not in handles:
                handles.append(h)
        projects.append(
            ResumeProject(
                name=name,
                header_line=cur_header,
                url=cur_url,
                repo_slug=slug,
                timeframe=timeframe,
                claims=list(cur_claims),
            )
        )
        cur_header = None
        cur_url = None
        cur_claims = []

    for line in proj_lines:
        stripped = line.strip()
        if not stripped:
            continue
        url_match = _URL_RE.fullmatch(stripped)
        if url_match:
            if cur_header is not None and cur_url is None:
                cur_url = stripped
            continue

        bm = _BULLET_RE.match(line)
        if bm:
            if cur_header is not None:
                cur_claims.append(stripped)
            continue

        # Indented continuation of previous bullet
        if cur_claims and (line.startswith("  ") or line.startswith("\t")):
            cur_claims[-1] = f"{cur_claims[-1]} {stripped}"
            continue

        # New project header line
        _flush_project()
        urls_inline = _URL_RE.findall(stripped)
        cur_header = stripped
        cur_url = urls_inline[0] if urls_inline else None

    _flush_project()

    identity = CandidateIdentity(
        full_name=full_name,
        emails=tuple(emails),
        handles=tuple(handles),
    )

    # 4. Build strictly PII-redacted text for LLM consumption (Skills + Projects only)
    redacted_parts: list[str] = []
    if skills:
        redacted_parts.append("SKILLS")
        redacted_parts.extend(skills)
    if projects:
        redacted_parts.append("\nPROJECTS")
        for p in projects:
            repo_tag = f" [repo: {p.repo_slug}]" if p.repo_slug else ""
            header_clean = _URL_RE.sub("", p.header_line).strip()
            redacted_parts.append(f"{header_clean}{repo_tag}")
            redacted_parts.extend(p.claims)

    redacted = "\n".join(redacted_parts)
    # Scrub any accidental occurrence of candidate identity tokens inside skills/project claims
    tokens_to_scrub: list[str] = []
    if full_name:
        tokens_to_scrub.append(full_name)
        for part in full_name.split():
            if len(part) >= 3:
                tokens_to_scrub.append(part)
    tokens_to_scrub.extend(emails)
    tokens_to_scrub.extend(handles)
    for tok in sorted(set(tokens_to_scrub), key=len, reverse=True):
        redacted = re.sub(re.escape(tok), "[CANDIDATE]", redacted, flags=re.IGNORECASE)

    return ParsedResume(
        identity=identity,
        skills=skills,
        projects=projects,
        redacted_text=redacted.strip(),
    )
