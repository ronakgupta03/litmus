from __future__ import annotations

import json
import re
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, field_validator, model_validator

Area = Literal["ownership", "understanding", "design_reasoning", "job_fit"]
BuildStatus = Literal["success", "failure", "unknown"]
ClaimStatus = Literal["verified", "contradicted", "unverifiable"]
Verdict = Literal["Author", "Not Author", "Inconclusive"]
SkillLevel = Literal[1, 2, 3, 4]

_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")


def to_one_line(text: str) -> str:
    """Collapse newlines and repeated whitespace into a single clean line."""
    cleaned = re.sub(r"[\r\n\t ]+", " ", text).strip()
    if not cleaned:
        raise ValueError("one_line text must contain at least one visible character")
    return cleaned


def _require_non_empty(value: str) -> str:
    if not value or not value.strip():
        raise ValueError("text must contain at least one visible character")
    return value


class CodeEvidence(BaseModel):
    type: Literal["code"] = "code"
    repo: str
    path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_lines(self) -> "CodeEvidence":
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        return self


class CommitEvidence(BaseModel):
    type: Literal["commit"] = "commit"
    repo: str
    commit: str

    @field_validator("commit")
    @classmethod
    def _check_sha(cls, v: str) -> str:
        if not _COMMIT_RE.match(v):
            raise ValueError("commit must be 7-40 lowercase hex characters")
        return v


class BuildEvidence(BaseModel):
    type: Literal["build"] = "build"
    repo: str
    quote: str | None = None

    @field_validator("quote")
    @classmethod
    def _check_quote(cls, v: str | None) -> str | None:
        if v is not None:
            return _require_non_empty(v)
        return None


class AnswerEvidence(BaseModel):
    type: Literal["answer"] = "answer"
    turn: int = Field(ge=1)
    quote: str

    @field_validator("quote")
    @classmethod
    def _check_quote(cls, v: str) -> str:
        return _require_non_empty(v)


class ResumeEvidence(BaseModel):
    type: Literal["resume"] = "resume"
    quote: str

    @field_validator("quote")
    @classmethod
    def _check_quote(cls, v: str) -> str:
        return _require_non_empty(v)


class JobDescriptionEvidence(BaseModel):
    type: Literal["job_description"] = "job_description"
    quote: str

    @field_validator("quote")
    @classmethod
    def _check_quote(cls, v: str) -> str:
        return _require_non_empty(v)


EvidenceItem = Annotated[
    Union[
        CodeEvidence,
        CommitEvidence,
        BuildEvidence,
        AnswerEvidence,
        ResumeEvidence,
        JobDescriptionEvidence,
    ],
    Field(discriminator="type"),
]


class ClaimItem(BaseModel):
    claim: str
    status: ClaimStatus
    evidence: list[EvidenceItem] = Field(default_factory=list)


class StatementItem(BaseModel):
    text: str
    evidence: list[EvidenceItem] = Field(min_length=1)


class ProjectBrief(BaseModel):
    name: str
    repo: str | None
    overview: str
    relevance: str
    build_status: BuildStatus
    claims: list[ClaimItem] = Field(default_factory=list)
    statements: list[StatementItem] = Field(default_factory=list)


class PlanItem(BaseModel):
    area: Area
    focus: str


class BriefReply(BaseModel):
    summary: str
    projects: list[ProjectBrief]
    plan: list[PlanItem] = Field(default_factory=list)


class SuggestionReply(BaseModel):
    question: str | None
    reason: str
    area: Area | None = None
    project: str | None = None
    evidence: list[EvidenceItem] | None = None

    @field_validator("question")
    @classmethod
    def _clean_question(cls, v: str | None) -> str | None:
        return None if v is None else to_one_line(v)

    @field_validator("reason")
    @classmethod
    def _clean_reason(cls, v: str) -> str:
        return to_one_line(v)


class FeedbackReply(BaseModel):
    assessment: str
    follow_up: str | None
    evidence: list[EvidenceItem] | None = None


class NoteItem(BaseModel):
    text: str
    evidence: list[EvidenceItem] = Field(default_factory=list)


class NotesReply(BaseModel):
    verified: list[NoteItem] = Field(default_factory=list)
    contradicted: list[NoteItem] = Field(default_factory=list)
    unclear: list[NoteItem] = Field(default_factory=list)


class ProjectVerdict(BaseModel):
    name: str
    repo: str | None
    verdict: Verdict
    evidence: list[EvidenceItem] = Field(default_factory=list)


class SkillScore(BaseModel):
    level: SkillLevel | None
    evidence: list[EvidenceItem] = Field(default_factory=list)


class SkillsBlock(BaseModel):
    ownership: SkillScore
    understanding: SkillScore
    design_reasoning: SkillScore


class JobFitItem(BaseModel):
    requirement: str
    level: SkillLevel | None
    evidence: list[EvidenceItem] = Field(default_factory=list)


class HeuristicItem(BaseModel):
    name: str
    raw_value: int | float | str
    threshold: int | float | str
    verdict: str
    source: str


class ReportReply(BaseModel):
    verdict: Verdict
    evidence: list[EvidenceItem] = Field(default_factory=list)
    summary: str
    projects: list[ProjectVerdict]
    skills: SkillsBlock
    job_fit: list[JobFitItem] = Field(default_factory=list)
    heuristics: list[HeuristicItem] = Field(default_factory=list)


class RankingItem(BaseModel):
    candidate: str
    reason: str

    @field_validator("reason")
    @classmethod
    def _clean_reason(cls, v: str) -> str:
        return to_one_line(v)


class RankingReply(BaseModel):
    ranking: list[RankingItem]


# Keys that the harness requires to remain present even when their value is None.
_NULLABLE_REQUIRED_KEYS = {"question", "follow_up", "repo", "level"}


def _prune_optional_nones(obj: object) -> object:
    if isinstance(obj, dict):
        cleaned: dict[str, object] = {}
        for k, v in obj.items():
            if v is None and k not in _NULLABLE_REQUIRED_KEYS:
                continue
            cleaned[k] = _prune_optional_nones(v)
        return cleaned
    if isinstance(obj, list):
        return [_prune_optional_nones(item) for item in obj]
    return obj


def to_harness_dict(model: BaseModel) -> dict:
    """Serialize a Pydantic reply model into a strict harness-compliant JSON dict."""
    raw = model.model_dump(mode="python")
    pruned = _prune_optional_nones(raw)
    # Round-trip with allow_nan=False to match harness/systems.py exactly.
    return json.loads(json.dumps(pruned, allow_nan=False))