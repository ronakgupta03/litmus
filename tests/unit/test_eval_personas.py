from pathlib import Path

from tests.eval_scorecard import KIT_DIR, run_full_scorecard


def test_full_phase6_verifiable_eval_scorecard_passes():
    if not KIT_DIR.is_dir():
        return
    summary = run_full_scorecard()
    assert summary["false_accusations"] == 0
    assert summary["fluency_fairness_invariant"] is True
    assert summary["demographic_fairness_invariant"] is True
    assert summary["repro_expert_identical"] is True
    assert summary["repro_attacker_identical"] is True
    assert summary["all_passed"] is True, f"Scorecard failed: {summary}"
