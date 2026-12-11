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