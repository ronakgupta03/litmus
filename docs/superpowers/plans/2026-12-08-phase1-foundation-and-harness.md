# Litmus Phase 1 — Foundation, Schemas, Local LLM & Harness Skeleton Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` (inline step-by-step `vigil` style) or `subagent-driven-development` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the Phase 1 foundation of **Litmus** — a clean `uv`-managed Python package with pinned config, harness-exact Pydantic schemas, a deterministic local LLM interface (`MockLLM` + `llama-cpp-python` GGUF adapter), and a 7-method `LitmusCopilot` skeleton passing `harness run`, `harness repro`, and `harness rank` with **Exit Code 0**.

**Architecture:** Clean modular package under `src/litmus/` with strict separation between configuration (`config.py`), JSON/schema validation (`schemas.py`), local inference (`llm/`), and the 7-method harness adapter (`copilot.py`). Phase 1 establishes the deterministic shell and verified harness plumbing so Phases 2–7 can plug in Forensics, Evidence Vault, Adaptive Interviewing, Verdict/Ranking, Adversarial Personas, and Kaggle T4 packaging without ever breaking harness compliance.

**Tech Stack:** Python 3.11+, `uv`, `pydantic>=2.10,<3`, `pytest>=8.3,<9`, optional `llama-cpp-python` (GGUF Q4_K_M on Kaggle T4 / RTX 2050), starter-kit `harness` (stdlib-only).

## Global Constraints

- Project root: `/home/asus-ronak/.gemini/antigravity/scratch/litmus`
- 100% local & offline at runtime; zero hosted LLM APIs.
- Hard limits: `start` <= 600s, `rank` <= 600s, all other methods (`suggest`, `asked`, `record`, `notes`, `report`) <= 20s (internal deadline: **16s**).
- Exact bit-for-bit reproducibility (`harness repro` Exit Code 0): no timestamps, no temp-dir paths, no RNG, no unsorted filesystem walks, greedy `temperature=0.0, seed=42`.
- Harness JSON rules: strict `int` (not `bool`), finite `float` (no `NaN`/`Inf`), omit optional keys instead of `null`, `one_line` text has no `\n`/`\r`, `asked` returns `{}`.
- Thread safety: harness calls all methods on its own worker thread (`harness-copilot`); never bind thread-affine handles in `__init__`.
- `rank()` runs on a fresh instance with zero `start()` state.
- **Human-only files:** NEVER create, draft, edit, or rewrite `RESEARCH.md` or `SOLUTION.md`.
- Keep `starter-kit/` and `runs/` in `.gitignore` so competition bundles and run outputs are never committed.

---

## Phase Roadmap Context (Where Phase 1 Fits)
- **Phase 1 (this plan):** Repo scaffold, config, strict schemas, local LLM interface (`MockLLM` + `llama-cpp-python`), Exit-Code-0 `LitmusCopilot` skeleton.
- **Phase 2:** Deterministic Forensics (`git_forensics`, `code_indexer`, `build_parser`, `doc_parser` + PII scrub, `injection_guard`) + `evidence.py` Vault + `retriever.py`.
- **Phase 3:** `start()` preparation, claim verification, project ranking, brief & 4-area plan.
- **Phase 4:** Adaptive Interview State Machine (`suggest`, `asked`, `record`, `notes`), anti-AI-cheating probes, human overrides, `ai_only` stopping rule.
- **Phase 5:** Conservative `report()` verdict/heuristics engine + standalone deterministic `rank()`.
- **Phase 6:** 6 scripted personas, adversarial prompt-injection tests, Fairness A/B swap tests, `harness repro` suite.
- **Phase 7:** Offline Kaggle T4 notebook (`notebooks/kaggle_submission.ipynb`), 7B vs 3B/4B benchmark, Latency/RAM/VRAM report.

---

### Task 1: Project Scaffold, Starter Kit Unpack & Pinned Config

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/litmus/__init__.py`
- Create: `src/litmus/config.py`
- Test: `tests/unit/test_config.py`

**Interfaces:**
- Consumes: Environment variables (`LITMUS_MODEL_TIER`, `LITMUS_MODEL_PATH`, `LITMUS_N_CTX`, `LITMUS_N_GPU_LAYERS`).
- Produces:
  - `ModelTier` (`Literal["mock", "laptop_1_5b", "kaggle_3b", "kaggle_7b"]`)
  - `LitmusConfig` frozen Pydantic model with `.from_env() -> LitmusConfig`

- [ ] **Step 1: Create `pyproject.toml`, `.gitignore`, and unpack `starter-kit/` locally (gitignored)**

Write `pyproject.toml`:
```toml
[project]
name = "litmus"
version = "0.1.0"
description = "Evidence-grounded local AI technical interviewer"
requires-python = ">=3.11,<3.13"
dependencies = [
    "pydantic==2.11.4",
]

[project.optional-dependencies]
dev = [
    "pytest==8.3.5",
]
forensics = [
    "tree-sitter==0.24.0",
    "tree-sitter-language-pack==0.7.3",
    "scikit-learn==1.6.1",
]
llm = [
    "llama-cpp-python==0.3.8",
]

[build-system]
requires = ["hatchling==1.27.0"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/litmus"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

Write `.gitignore`:
```gitignore
.venv/
__pycache__/
*.pyc
.pytest_cache/
starter-kit/
runs/
models/
*.gguf
.env
```

Unpack the starter kit zip into `starter-kit/` (gitignored) and sync the dev environment:
```bash
cd /home/asus-ronak/.gemini/antigravity/scratch/litmus
unzip -q "/home/asus-ronak/Downloads/Asysment AI Interviewer Track-20261207T155908Z-1-001/Asysment AI Interviewer Track/AI-interviewer-starter-kit.zip" -d .
uv sync --extra dev
```
Expected: `starter-kit/harness/__init__.py` exists, `git status` does NOT show `starter-kit/`, and `.venv/` is created.

- [ ] **Step 2: Write the failing test for `LitmusConfig`**

Create `tests/unit/test_config.py`:
```python
from litmus.config import LitmusConfig


def test_default_config_is_deterministic_and_safe():
    cfg = LitmusConfig()
    assert cfg.model_tier == "mock"
    assert cfg.temperature == 0.0
    assert cfg.seed == 42
    assert cfg.call_budget_seconds == 16.0
    assert cfg.start_budget_seconds == 540.0
    assert cfg.max_questions == 10


def test_config_from_env_overrides_tier_and_path(monkeypatch):
    monkeypatch.setenv("LITMUS_MODEL_TIER", "kaggle_7b")
    monkeypatch.setenv("LITMUS_MODEL_PATH", "/kaggle/working/qwen2.5-coder-7b.gguf")
    monkeypatch.setenv("LITMUS_N_CTX", "4096")
    cfg = LitmusConfig.from_env()
    assert cfg.model_tier == "kaggle_7b"
    assert cfg.model_path == "/kaggle/working/qwen2.5-coder-7b.gguf"
    assert cfg.n_ctx == 4096
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/unit/test_config.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'litmus'`

- [ ] **Step 4: Implement `src/litmus/__init__.py` and `src/litmus/config.py`**

Create `src/litmus/__init__.py`:
```python
"""Litmus: evidence-grounded local AI technical interviewer."""

__version__ = "0.1.0"
```

Create `src/litmus/config.py`:
```python
from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ModelTier = Literal["mock", "laptop_1_5b", "kaggle_3b", "kaggle_7b"]

PINNED_MODELS: dict[str, dict[str, str]] = {
    "laptop_1_5b": {
        "repo_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
    },
    "kaggle_3b": {
        "repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
        "filename": "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
    },
    "kaggle_7b": {
        "repo_id": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "filename": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
    },
}


class LitmusConfig(BaseModel):
    """Immutable runtime configuration with strict determinism and latency budgets."""

    model_config = ConfigDict(frozen=True)

    model_tier: ModelTier = "mock"
    model_path: str | None = None
    n_ctx: int = Field(default=8192, ge=1024, le=32768)
    n_batch: int = Field(default=512, ge=64, le=2048)
    n_gpu_layers: int = -1
    temperature: float = 0.0
    seed: int = 42
    max_questions: int = 10
    start_budget_seconds: float = 540.0
    call_budget_seconds: float = 16.0
    rank_budget_seconds: float = 540.0
    suggest_max_tokens: int = 220
    record_max_tokens: int = 260
    report_max_tokens: int = 350

    @classmethod
    def from_env(cls) -> "LitmusConfig":
        tier = os.environ.get("LITMUS_MODEL_TIER", "mock")
        model_path = os.environ.get("LITMUS_MODEL_PATH") or None
        n_ctx = int(os.environ.get("LITMUS_N_CTX", "8192"))
        n_gpu_layers = int(os.environ.get("LITMUS_N_GPU_LAYERS", "-1"))
        return cls(
            model_tier=tier,  # type: ignore[arg-type]
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
        )
```

- [ ] **Step 5: Run test to verify it passes and commit**

Run: `uv run pytest tests/unit/test_config.py -v`  
Expected: `2 passed`

```bash
git add pyproject.toml .gitignore src/litmus/__init__.py src/litmus/config.py tests/unit/test_config.py
git commit -m "feat: scaffold litmus package and deterministic config"
```

---

### Task 2: Harness-Exact Pydantic Schemas & JSON Hygiene

**Files:**
- Create: `src/litmus/schemas.py`
- Test: `tests/unit/test_schemas.py`

**Interfaces:**
- Consumes: Pydantic v2.
- Produces:
  - Evidence models: `CodeEvidence`, `CommitEvidence`, `BuildEvidence`, `AnswerEvidence`, `ResumeEvidence`, `JobDescriptionEvidence`, `EvidenceItem`
  - Reply models: `BriefReply`, `SuggestionReply`, `FeedbackReply`, `NotesReply`, `ReportReply`, `RankingReply`
  - Helpers: `to_one_line(text: str) -> str`, `to_harness_dict(model: BaseModel) -> dict` (strips `None` from optional-not-nullable keys and enforces finite JSON)

- [ ] **Step 1: Write failing tests for harness schema edge cases**

Create `tests/unit/test_schemas.py`:
```python
import pytest

from litmus.schemas import (
    BuildEvidence,
    CodeEvidence,
    CommitEvidence,
    RankingItem,
    RankingReply,
    SuggestionReply,
    to_harness_dict,
    to_one_line,
)


def test_to_one_line_collapses_newlines_and_whitespace():
    assert to_one_line("Line one\nLine two\r\n  Line three  ") == "Line one Line two Line three"


def test_suggestion_omits_optional_none_keys():
    s = SuggestionReply(question=None, reason="All four areas are covered.")
    payload = to_harness_dict(s)
    assert payload == {"question": None, "reason": "All four areas are covered."}
    assert "area" not in payload
    assert "project" not in payload
    assert "evidence" not in payload


def test_build_evidence_omits_quote_when_none():
    b = BuildEvidence(repo="demo-repo")
    payload = to_harness_dict(b)
    assert payload == {"type": "build", "repo": "demo-repo"}


def test_commit_evidence_requires_lowercase_hex():
    with pytest.raises(ValueError):
        CommitEvidence(repo="demo", commit="ABCDEF1234")
    c = CommitEvidence(repo="demo", commit="abcdef1234567")
    assert c.commit == "abcdef1234567"


def test_code_evidence_rejects_invalid_line_range():
    with pytest.raises(ValueError):
        CodeEvidence(repo="demo", path="src/app.py", start_line=10, end_line=5)


def test_ranking_reply_enforces_one_line_reason():
    r = RankingReply(
        ranking=[RankingItem(candidate="candidate_01", reason="Strong\nownership")]
    )
    assert "\n" not in r.ranking[0].reason
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/test_schemas.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'litmus.schemas'`

- [ ] **Step 3: Implement `src/litmus/schemas.py`**

Create `src/litmus/schemas.py`:
```python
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
```

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `uv run pytest tests/unit/test_schemas.py -v`  
Expected: `6 passed`

```bash
git add src/litmus/schemas.py tests/unit/test_schemas.py
git commit -m "feat: add harness-exact Pydantic schemas and JSON hygiene helpers"
```

---

### Task 3: Local LLM Interface (`MockLLM` + `llama-cpp-python` Adapter)

**Files:**
- Create: `src/litmus/llm/__init__.py`
- Create: `src/litmus/llm/base.py`
- Create: `src/litmus/llm/mock.py`
- Create: `src/litmus/llm/llama_cpp.py`
- Test: `tests/unit/test_llm.py`

**Interfaces:**
- Consumes: `LitmusConfig` from `litmus.config`.
- Produces:
  - `LLMResponse(data: dict, prompt_tokens: int, completion_tokens: int, elapsed_seconds: float, finish_reason: str)`
  - `LocalLLM` ABC with `complete_json(system_prompt: str, user_prompt: str, json_schema: dict, max_tokens: int, deadline_seconds: float) -> LLMResponse`
  - `MockLLM(LocalLLM)` (0 VRAM, deterministic)
  - `LlamaCppLLM(LocalLLM)` (lazy-loaded `llama_cpp.Llama`, GBNF grammar, `temp=0`, `seed=42`)
  - `build_llm(config: LitmusConfig) -> LocalLLM`

- [ ] **Step 1: Write failing tests for `MockLLM` and `build_llm`**

Create `tests/unit/test_llm.py`:
```python
from litmus.config import LitmusConfig
from litmus.llm import MockLLM, build_llm


def test_build_llm_returns_mock_for_mock_tier():
    llm = build_llm(LitmusConfig(model_tier="mock"))
    assert isinstance(llm, MockLLM)


def test_mock_llm_is_deterministic_and_returns_valid_dict():
    llm = MockLLM(default_payload={"status": "ok", "score": 2})
    schema = {"type": "object", "properties": {"status": {"type": "string"}}}
    r1 = llm.complete_json("sys", "user", schema, max_tokens=64, deadline_seconds=5.0)
    r2 = llm.complete_json("sys", "user", schema, max_tokens=64, deadline_seconds=5.0)
    assert r1.data == r2.data == {"status": "ok", "score": 2}
    assert r1.finish_reason == "stop"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/test_llm.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'litmus.llm'`

- [ ] **Step 3: Implement `src/litmus/llm/` package**

Create `src/litmus/llm/base.py`:
```python
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMResponse:
    data: dict
    prompt_tokens: int
    completion_tokens: int
    elapsed_seconds: float
    finish_reason: str


class LocalLLM(ABC):
    """Minimal native interface for deterministic local structured JSON generation."""

    @abstractmethod
    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict,
        max_tokens: int,
        deadline_seconds: float,
    ) -> LLMResponse:
        raise NotImplementedError
```

Create `src/litmus/llm/mock.py`:
```python
from __future__ import annotations

from litmus.llm.base import LLMResponse, LocalLLM


class MockLLM(LocalLLM):
    """Zero-VRAM deterministic backend for rapid local dev, unit tests, and CI."""

    def __init__(self, default_payload: dict | None = None) -> None:
        self._default_payload = default_payload or {}

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict,
        max_tokens: int,
        deadline_seconds: float,
    ) -> LLMResponse:
        return LLMResponse(
            data=dict(self._default_payload),
            prompt_tokens=len(system_prompt.split()) + len(user_prompt.split()),
            completion_tokens=len(str(self._default_payload).split()),
            elapsed_seconds=0.0,
            finish_reason="stop",
        )
```

Create `src/litmus/llm/llama_cpp.py`:
```python
from __future__ import annotations

import json
import time
from typing import Any

from litmus.config import LitmusConfig
from litmus.llm.base import LLMResponse, LocalLLM


class LlamaCppLLM(LocalLLM):
    """Deterministic llama-cpp-python backend with GBNF JSON schema enforcement."""

    def __init__(self, config: LitmusConfig) -> None:
        self._config = config
        self._llm: Any | None = None
        self._grammar_cache: dict[str, Any] = {}

    def _ensure_loaded(self) -> Any:
        if self._llm is not None:
            return self._llm
        if not self._config.model_path:
            raise ValueError("LITMUS_MODEL_PATH must be set for llama-cpp-python tiers")
        from llama_cpp import Llama  # Lazy import: keeps MockLLM 0-VRAM and instant

        self._llm = Llama(
            model_path=self._config.model_path,
            n_ctx=self._config.n_ctx,
            n_batch=self._config.n_batch,
            n_gpu_layers=self._config.n_gpu_layers,
            seed=self._config.seed,
            flash_attn=False,
            type_k=8,
            type_v=8,
            verbose=False,
        )
        return self._llm

    def _get_grammar(self, json_schema: dict) -> Any:
        from llama_cpp import LlamaGrammar

        key = json.dumps(json_schema, sort_keys=True)
        if key not in self._grammar_cache:
            self._grammar_cache[key] = LlamaGrammar.from_json_schema(key)
        return self._grammar_cache[key]

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict,
        max_tokens: int,
        deadline_seconds: float,
    ) -> LLMResponse:
        t0 = time.monotonic()
        llm = self._ensure_loaded()
        llm.reset()
        grammar = self._get_grammar(json_schema)

        result = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            top_k=1,
            top_p=1.0,
            min_p=0.0,
            repeat_penalty=1.0,
            seed=self._config.seed,
            max_tokens=max_tokens,
            grammar=grammar,
        )
        elapsed = time.monotonic() - t0
        choice = result["choices"][0]
        content = choice["message"]["content"]
        usage = result.get("usage", {})
        return LLMResponse(
            data=json.loads(content),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            elapsed_seconds=elapsed,
            finish_reason=str(choice.get("finish_reason", "stop")),
        )
```

Create `src/litmus/llm/__init__.py`:
```python
from __future__ import annotations

from litmus.config import LitmusConfig
from litmus.llm.base import LLMResponse, LocalLLM
from litmus.llm.llama_cpp import LlamaCppLLM
from litmus.llm.mock import MockLLM


def build_llm(config: LitmusConfig) -> LocalLLM:
    if config.model_tier == "mock":
        return MockLLM()
    return LlamaCppLLM(config)


__all__ = ["LLMResponse", "LocalLLM", "MockLLM", "LlamaCppLLM", "build_llm"]
```

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `uv run pytest tests/unit/test_llm.py -v`  
Expected: `2 passed`

```bash
git add src/litmus/llm/ tests/unit/test_llm.py
git commit -m "feat: add LocalLLM interface with MockLLM and deterministic llama-cpp adapter"
```

---

### Task 4: Exit-Code-0 `LitmusCopilot` Skeleton + Real Harness Verification

**Files:**
- Create: `src/litmus/copilot.py`
- Test: `tests/unit/test_copilot_skeleton.py`

**Interfaces:**
- Consumes: `LitmusConfig`, `litmus.schemas.*`, `build_llm`.
- Produces: `LitmusCopilot` with all 7 harness methods (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`).

- [ ] **Step 1: Write failing unit test for 0-turn and 1-turn lifecycle**

Create `tests/unit/test_copilot_skeleton.py`:
```python
from pathlib import Path

from litmus.copilot import LitmusCopilot


def test_zero_turn_report_is_inconclusive_and_null_levels(tmp_path: Path):
    resume_txt = tmp_path / "resume.txt"
    resume_txt.write_text("Projects\nDemoApp\n", encoding="utf-8")
    jd = tmp_path / "jd.md"
    jd.write_text("# Role\n## Requirements\nMust have:\n- Python: write clean code.\n", encoding="utf-8")

    copilot = LitmusCopilot()
    brief = copilot.start(
        resume={"pdf_path": str(tmp_path / "resume.pdf"), "text_path": str(resume_txt)},
        repos=[],
        job_description={"path": str(jd)},
        build_results=[],
        mode="copilot",
    )
    assert brief["summary"]
    notes = copilot.notes()
    assert set(notes.keys()) == {"verified", "contradicted", "unclear"}

    report = copilot.report()
    assert report["verdict"] == "Inconclusive"
    assert report["skills"]["ownership"]["level"] is None


def test_rank_works_on_fresh_instance_without_start():
    copilot = LitmusCopilot()
    res = copilot.rank(
        job_description={"path": "/nonexistent/unused_in_phase1.md"},
        reports=[
            {"candidate": "candidate_02", "report": {"verdict": "Inconclusive"}},
            {"candidate": "candidate_01", "report": {"verdict": "Inconclusive"}},
        ],
    )
    assert [r["candidate"] for r in res["ranking"]] == ["candidate_01", "candidate_02"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/test_copilot_skeleton.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'litmus.copilot'`

- [ ] **Step 3: Implement `src/litmus/copilot.py`**

Create `src/litmus/copilot.py`:
```python
from __future__ import annotations

from litmus.config import LitmusConfig
from litmus.llm import LocalLLM, build_llm
from litmus.schemas import (
    BriefReply,
    FeedbackReply,
    NoteItem,
    NotesReply,
    PlanItem,
    ProjectBrief,
    ProjectVerdict,
    RankingItem,
    RankingReply,
    ReportReply,
    SkillScore,
    SkillsBlock,
    SuggestionReply,
    to_harness_dict,
)


class LitmusCopilot:
    """7-method harness adapter for the Litmus AI Interviewer."""

    def __init__(self, config: LitmusConfig | None = None, llm: LocalLLM | None = None) -> None:
        # Never open thread-affine handles here; harness runs methods on a worker thread.
        self._config = config or LitmusConfig.from_env()
        self._llm = llm
        self._mode: str = "copilot"
        self._projects: list[dict] = []
        self._turns: list[dict] = []
        self._pending_question: str | None = None

    def _get_llm(self) -> LocalLLM:
        if self._llm is None:
            self._llm = build_llm(self._config)
        return self._llm

    def start(
        self,
        resume: dict,
        repos: list[dict],
        job_description: dict,
        build_results: list[dict],
        mode: str,
    ) -> dict:
        self._mode = mode
        self._turns = []
        self._pending_question = None

        build_by_repo = {b["repo"]: b["status"] for b in build_results}
        self._projects = []
        project_briefs: list[ProjectBrief] = []

        for repo in repos:
            name = repo["name"]
            status = build_by_repo.get(name, "unknown")
            self._projects.append({"name": name, "repo": name, "build_status": status})
            project_briefs.append(
                ProjectBrief(
                    name=name,
                    repo=name,
                    overview=f"Repository '{name}' loaded for Phase 1 skeleton verification.",
                    relevance="Pending Phase 3 job-description relevance analysis.",
                    build_status=status,  # type: ignore[arg-type]
                    claims=[],
                    statements=[],
                )
            )

        plan = [
            PlanItem(area="ownership", focus="Verify authorship and commit history."),
            PlanItem(area="understanding", focus="Verify how core components work."),
            PlanItem(area="design_reasoning", focus="Probe architectural trade-offs."),
            PlanItem(area="job_fit", focus="Evaluate concrete job description requirements."),
        ]
        brief = BriefReply(
            summary=f"Phase 1 skeleton prepared {len(project_briefs)} repository project(s) in {mode} mode.",
            projects=project_briefs,
            plan=plan,
        )
        return to_harness_dict(brief)

    def suggest(self) -> dict:
        if self._mode == "ai_only" and len(self._turns) >= 1:
            return to_harness_dict(
                SuggestionReply(
                    question=None,
                    reason="Phase 1 skeleton completed its single probe turn in ai_only mode.",
                )
            )
        target = self._projects[0]["name"] if self._projects else "your primary project"
        return to_harness_dict(
            SuggestionReply(
                question=f"In a few sentences, what does {target} do and what part did you build?",
                reason="Opening level-1 understanding and ownership probe.",
                area="understanding",
                project=target,
            )
        )

    def asked(self, question: str) -> dict:
        self._pending_question = question
        return {}

    def record(self, candidate_answer: str) -> dict:
        turn_num = len(self._turns) + 1
        self._turns.append(
            {
                "turn": turn_num,
                "question": self._pending_question or "",
                "answer": candidate_answer,
            }
        )
        self._pending_question = None
        word_count = len(candidate_answer.split())
        feedback = FeedbackReply(
            assessment=f"Turn {turn_num} recorded ({word_count} words); Phase 4 will grade technical accuracy.",
            follow_up=None,
        )
        return to_harness_dict(feedback)

    def notes(self) -> dict:
        unclear = [
            NoteItem(text="Awaiting Phase 2-4 forensics and answer evaluation.", evidence=[])
        ]
        return to_harness_dict(NotesReply(verified=[], contradicted=[], unclear=unclear))

    def report(self) -> dict:
        project_verdicts = [
            ProjectVerdict(
                name=p["name"],
                repo=p["repo"],
                verdict="Inconclusive",
                evidence=[],
            )
            for p in self._projects
        ]
        null_skill = SkillScore(level=None, evidence=[])
        report = ReportReply(
            verdict="Inconclusive",
            evidence=[],
            summary=(
                "Insufficient evidence in Phase 1 skeleton; all verdicts remain Inconclusive "
                "and all skill levels are null until forensics and grading are wired."
            ),
            projects=project_verdicts,
            skills=SkillsBlock(
                ownership=null_skill,
                understanding=null_skill,
                design_reasoning=null_skill,
            ),
            job_fit=[],
            heuristics=[],
        )
        return to_harness_dict(report)

    def rank(self, job_description: dict, reports: list[dict]) -> dict:
        ordered = sorted(reports, key=lambda r: r["candidate"])
        items = [
            RankingItem(
                candidate=entry["candidate"],
                reason=(
                    f"Phase 1 deterministic baseline order; verdict is "
                    f"{entry.get('report', {}).get('verdict', 'Inconclusive')}."
                ),
            )
            for entry in ordered
        ]
        return to_harness_dict(RankingReply(ranking=items))
```

- [ ] **Step 4: Run unit tests AND real starter-kit harness checks (`run`, `repro`, `rank`)**

Run:
```bash
cd /home/asus-ronak/.gemini/antigravity/scratch/litmus
uv run pytest -v
PYTHONPATH=src:starter-kit uv run python -m harness run \
  --class src/litmus/copilot.py:LitmusCopilot \
  --candidate starter-kit/candidates/candidate_01 \
  --script starter-kit/examples/scripts/demo_script.json \
  --out runs/phase1-demo
PYTHONPATH=src:starter-kit uv run python -m harness repro \
  --class src/litmus/copilot.py:LitmusCopilot \
  --candidate starter-kit/candidates/candidate_01 \
  --script starter-kit/examples/scripts/demo_script.json \
  --out runs/phase1-repro
```
Expected:
- `pytest`: all tests PASS
- `harness run`: `No problems found in the replies.` + `Exit code: 0`
- `harness repro`: identical runs + `Exit code: 0`

- [ ] **Step 5: Commit Phase 1 skeleton**

```bash
git add src/litmus/copilot.py tests/unit/test_copilot_skeleton.py
git commit -m "feat: add Exit-Code-0 LitmusCopilot skeleton verified with harness"
```
