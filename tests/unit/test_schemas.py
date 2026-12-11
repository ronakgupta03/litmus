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