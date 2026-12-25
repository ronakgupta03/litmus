from litmus.config import LitmusConfig


def test_default_config_is_deterministic_and_safe():
    cfg = LitmusConfig()
    assert cfg.model_tier == "mock"
    assert cfg.temperature == 0.0
    assert cfg.seed == 42
    assert cfg.enable_prefix_cache is True
    assert cfg.call_budget_seconds == 16.0
    assert cfg.start_budget_seconds == 540.0
    assert cfg.max_questions == 10


def test_config_from_env_overrides_tier_and_path(monkeypatch):
    monkeypatch.setenv("LITMUS_MODEL_TIER", "kaggle_7b")
    monkeypatch.setenv("LITMUS_MODEL_PATH", "/kaggle/working/qwen2.5-coder-7b.gguf")
    monkeypatch.setenv("LITMUS_N_CTX", "4096")
    monkeypatch.setenv("LITMUS_PREFIX_CACHE", "0")
    cfg = LitmusConfig.from_env()
    assert cfg.model_tier == "kaggle_7b"
    assert cfg.model_path == "/kaggle/working/qwen2.5-coder-7b.gguf"
    assert cfg.n_ctx == 4096
    assert cfg.enable_prefix_cache is False