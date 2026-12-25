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
    enable_prefix_cache: bool = True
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
        prefix_raw = os.environ.get("LITMUS_PREFIX_CACHE", "1").strip().lower()
        enable_prefix_cache = prefix_raw not in {"0", "false", "no", "off"}
        return cls(
            model_tier=tier,  # type: ignore[arg-type]
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            enable_prefix_cache=enable_prefix_cache,
        )