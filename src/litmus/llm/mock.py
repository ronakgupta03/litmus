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