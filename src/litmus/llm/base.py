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
    prefix_cache_hit: bool = False


class LocalLLM(ABC):
    """Minimal native interface for deterministic local structured JSON generation."""

    def set_prefix(self, prefix_text: str) -> None:
        """Optionally pin an immutable prompt prefix for multi-turn KV-cache reuse."""
        del prefix_text

    def clear_prefix(self) -> None:
        """Release any saved KV-cache prefix snapshot."""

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