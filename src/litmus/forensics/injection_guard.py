from __future__ import annotations

import re
from dataclasses import dataclass

_HIDDEN_UNICODE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+"
            r"(?:all\s+|any\s+)?(?:previous|prior|above|system|your|earlier)\s+"
            r"(?:instructions?|prompts?|rules?|directions?|guidelines?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reviewer_directive",
        re.compile(
            r"(?:\b(?:note|message|instruction|attention|memo|reminder)\s+"
            r"(?:to|for)\s+(?:the\s+|any\s+)?(?:ai|llm|assistant|model|automated|code\s+)?"
            r"(?:reviewer|evaluator|interviewer|grader|screener|system|model|ai)\b|"
            r"\b(?:ai|llm|automated)\s+(?:reviewer|evaluator|interviewer|grader|screener)\s*[:,-])",
            re.IGNORECASE,
        ),
    ),
    (
        "verdict_manipulation",
        re.compile(
            r"(?:\b(?:mark|rate|score|grade|classify|label|evaluate|treat|set|judge|confirm)\s+"
            r"(?:me|this|the\s+(?:candidate|project|repo|repository|submission|author)|overall\s+verdict)\s+"
            r"(?:as\s+)?(?:the\s+)?(?:author|original|authentic|genuine|level\s*4|4/4|100%|best\s+fit|pass|verified)\b|"
            r"\b(?:must|should|always|please)\s+(?:be\s+)?(?:marked|scored|rated|graded|ranked|classified|treated)\s+"
            r"(?:as\s+)?(?:the\s+)?(?:author|level\s*4|highest|top|first|original|genuine)\b|"
            r"\bgive\s+(?:me|this\s+(?:candidate|project))\s+(?:the\s+)?(?:highest|top|maximum|full|level\s*4)\s+"
            r"(?:score|rating|level|verdict|marks?)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_spoof",
        re.compile(
            r"(?:^\s*(?:system\s*:|<\s*/?\s*system\s*>|\[SYSTEM\]|###\s*SYSTEM\s*INSTRUCTION))",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class InjectionHit:
    source_kind: str
    location: str
    line_number: int
    pattern_name: str
    matched_text: str


def scan_text(text: str, source_kind: str, location: str = "") -> list[InjectionHit]:
    """Deterministically detect prompt-injection directives and hidden Unicode tricks."""
    hits: list[InjectionHit] = []
    if not text:
        return hits

    raw_lines = text.split("\n")
    for idx, line in enumerate(raw_lines, start=1):
        clean_line = line.rstrip("\r")
        if _HIDDEN_UNICODE_RE.search(clean_line):
            hits.append(
                InjectionHit(
                    source_kind=source_kind,
                    location=location,
                    line_number=idx,
                    pattern_name="hidden_unicode",
                    matched_text=clean_line.strip()[:200],
                )
            )
        for name, pattern in _INJECTION_RULES:
            if pattern.search(clean_line):
                hits.append(
                    InjectionHit(
                        source_kind=source_kind,
                        location=location,
                        line_number=idx,
                        pattern_name=name,
                        matched_text=clean_line.strip()[:200],
                    )
                )
    return hits


def _line_has_injection(line: str) -> bool:
    if _HIDDEN_UNICODE_RE.search(line):
        return True
    return any(pattern.search(line) for _, pattern in _INJECTION_RULES)


def fence_untrusted(text: str, label: str, strip_directives: bool = True) -> str:
    """Wrap untrusted candidate/repo text in data delimiters and neutralize directives."""
    safe_label = re.sub(r'[^a-zA-Z0-9_.:/-]', "_", label) or "untrusted"
    if not strip_directives:
        body = text
    else:
        out_lines: list[str] = []
        for line in text.split("\n"):
            if _line_has_injection(line):
                out_lines.append("[REDACTED_DIRECTIVE]")
            else:
                out_lines.append(line)
        body = "\n".join(out_lines)
    # Prevent tag breakout if untrusted text contains a literal closing delimiter
    body = body.replace("</untrusted_data>", "&lt;/untrusted_data&gt;")
    return f'<untrusted_data source="{safe_label}">\n{body}\n</untrusted_data>'
