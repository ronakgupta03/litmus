from __future__ import annotations

import json
import time
from typing import Any

from litmus.config import LitmusConfig
from litmus.llm.base import LLMResponse, LocalLLM


class LlamaCppLLM(LocalLLM):
    """Deterministic llama-cpp-python backend with GBNF JSON schema & KV-cache prefix reuse."""

    def __init__(self, config: LitmusConfig) -> None:
        self._config = config
        self._llm: Any | None = None
        self._grammar_cache: dict[str, Any] = {}
        self._prefix_text: str | None = None
        self._prefix_state: Any | None = None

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

    def set_prefix(self, prefix_text: str) -> None:
        """Pre-evaluate and snapshot KV-cache state for the immutable interview prefix."""
        self._prefix_text = prefix_text
        self._prefix_state = None
        if not self._config.enable_prefix_cache or not prefix_text:
            return
        llm = self._ensure_loaded()
        llm.reset()
        tokens = llm.tokenize(prefix_text.encode("utf-8"), add_bos=True)
        if tokens:
            llm.eval(tokens)
            self._prefix_state = llm.save_state()

    def clear_prefix(self) -> None:
        self._prefix_text = None
        self._prefix_state = None

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict,
        max_tokens: int,
        deadline_seconds: float,
    ) -> LLMResponse:
        del deadline_seconds
        t0 = time.monotonic()
        llm = self._ensure_loaded()
        prefix_hit = False
        if self._config.enable_prefix_cache and self._prefix_state is not None:
            llm.load_state(self._prefix_state)
            prefix_hit = True
        else:
            llm.reset()
        grammar = self._get_grammar(json_schema)

        effective_system = (
            f"{self._prefix_text}\n\n{system_prompt}"
            if self._prefix_text and not prefix_hit
            else system_prompt
        )
        result = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": effective_system},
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
            prefix_cache_hit=prefix_hit,
        )