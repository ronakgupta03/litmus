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