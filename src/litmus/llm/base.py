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