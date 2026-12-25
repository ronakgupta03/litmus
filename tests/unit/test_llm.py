import pytest

from litmus.config import LitmusConfig
from litmus.llm import LlamaCppLLM, MockLLM, build_llm


def test_build_llm_returns_mock_for_mock_tier():
    llm = build_llm(LitmusConfig(model_tier="mock"))
    assert isinstance(llm, MockLLM)


def test_build_llm_returns_llama_cpp_for_gpu_tiers():
    llm = build_llm(LitmusConfig(model_tier="kaggle_7b"))
    assert isinstance(llm, LlamaCppLLM)


def test_mock_llm_is_deterministic_and_returns_valid_dict():
    llm = MockLLM(default_payload={"status": "ok", "score": 2})
    schema = {"type": "object", "properties": {"status": {"type": "string"}}}
    r1 = llm.complete_json("sys", "user", schema, max_tokens=64, deadline_seconds=5.0)
    r2 = llm.complete_json("sys", "user", schema, max_tokens=64, deadline_seconds=5.0)
    assert r1.data == r2.data == {"status": "ok", "score": 2}
    assert r1.finish_reason == "stop"
    assert r1.prefix_cache_hit is False


def test_mock_llm_tracks_prefix_cache_lifecycle():
    llm = MockLLM(default_payload={"ok": True})
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}

    llm.set_prefix("Immutable system + evidence vault prefix")
    r_hit = llm.complete_json("sys", "turn 1", schema, max_tokens=32, deadline_seconds=5.0)
    assert r_hit.prefix_cache_hit is True

    llm.clear_prefix()
    r_miss = llm.complete_json("sys", "turn 2", schema, max_tokens=32, deadline_seconds=5.0)
    assert r_miss.prefix_cache_hit is False


def test_llama_cpp_llm_requires_model_path_when_loaded():
    llm = LlamaCppLLM(LitmusConfig(model_tier="kaggle_7b", model_path=None))
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    with pytest.raises(ValueError, match="LITMUS_MODEL_PATH"):
        llm.complete_json("sys", "user", schema, max_tokens=32, deadline_seconds=5.0)
