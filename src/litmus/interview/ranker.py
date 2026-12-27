from __future__ import annotations

import os
from dataclasses import dataclass

from litmus.forensics.doc_parser import parse_job_description
from litmus.schemas import RankingItem, RankingReply, to_one_line

_OWNERSHIP_TIER = {
    "Author": 2,
    "Inconclusive": 1,
    "Not Author": 0,
}


@dataclass(frozen=True)
class _ScoredCandidate:
    candidate: str
    verdict: str
    ownership_tier: int
    job_fit_avg: float
    must_have_avg: float
    core_skill_avg: float
    composite: float
    potential_if_author: float


def _read_jd_priorities(jd_path: str | None) -> dict[str, str]:
    if not jd_path or not os.path.isfile(jd_path):
        return {}
    with open(jd_path, "rb") as handle:
        md = handle.read().decode("utf-8", "replace")
    parsed = parse_job_description(md)
    mapping: dict[str, str] = {}
    for req in parsed.requirements:
        mapping[req.requirement.strip().lower()] = req.priority
        mapping[req.topic.strip().lower()] = req.priority
    return mapping


def _score_candidate(entry: dict, jd_priorities: dict[str, str]) -> _ScoredCandidate:
    cid = str(entry["candidate"])
    rep = entry.get("report") or {}
    verdict = str(rep.get("verdict", "Inconclusive"))
    tier = _OWNERSHIP_TIER.get(verdict, 1)

    # Weighted job-fit score (must_have = 2.0, nice_to_have = 1.0); ignores project count & resume length
    jf_list = rep.get("job_fit") or []
    weighted_sum = 0.0
    weight_total = 0.0
    must_vals: list[float] = []

    for item in jf_list:
        req_text = str(item.get("requirement", "")).strip().lower()
        topic = req_text.split(":", 1)[0].strip()
        prio = jd_priorities.get(req_text) or jd_priorities.get(topic) or "must_have"
        w = 2.0 if prio == "must_have" else 1.0
        lvl = item.get("level")
        val = float(lvl) if isinstance(lvl, int) and not isinstance(lvl, bool) and 1 <= lvl <= 4 else 0.0
        weighted_sum += w * val
        weight_total += w
        if prio == "must_have":
            must_vals.append(val)

    job_fit_avg = (weighted_sum / weight_total) if weight_total > 0 else 0.0
    must_have_avg = (sum(must_vals) / len(must_vals)) if must_vals else job_fit_avg

    skills = rep.get("skills") or {}
    skill_vals: list[float] = []
    for key in ("ownership", "understanding", "design_reasoning"):
        sc = skills.get(key) or {}
        lvl = sc.get("level")
        val = float(lvl) if isinstance(lvl, int) and not isinstance(lvl, bool) and 1 <= lvl <= 4 else 0.0
        skill_vals.append(val)
    core_skill_avg = sum(skill_vals) / 3.0 if skill_vals else 0.0

    # Composite prioritizes verified ownership + weighted job_fit; Not Author is strictly quarantined below all others
    composite = (tier * 3.5) + (job_fit_avg * 2.0) + (core_skill_avg * 0.75)
    potential_if_author = (2 * 3.5) + (job_fit_avg * 2.0) + (core_skill_avg * 0.75)

    return _ScoredCandidate(
        candidate=cid,
        verdict=verdict,
        ownership_tier=tier,
        job_fit_avg=round(job_fit_avg, 4),
        must_have_avg=round(must_have_avg, 4),
        core_skill_avg=round(core_skill_avg, 4),
        composite=round(composite, 4),
        potential_if_author=round(potential_if_author, 4),
    )


def rank_candidates(job_description: dict, reports: list[dict]) -> RankingReply:
    """Standalone Tier-0 deterministic ranker (0 VRAM, <10ms, bit-for-bit reproducible)."""
    jd_priorities = _read_jd_priorities(job_description.get("path"))
    scored = [_score_candidate(entry, jd_priorities) for entry in reports]

    # Sort deterministically: Not Author always quarantined last, then composite, job_fit, core skills, candidate ID
    scored.sort(
        key=lambda s: (
            0 if s.ownership_tier > 0 else 1,
            -s.composite,
            -s.job_fit_avg,
            -s.core_skill_avg,
            s.candidate,
        )
    )

    ranking_items: list[RankingItem] = []
    for idx, sc in enumerate(scored):
        if sc.verdict == "Author":
            reason = (
                f"Verified Author with weighted job_fit {sc.job_fit_avg:.2f}/4.00 "
                f"and core skills {sc.core_skill_avg:.2f}/4.00."
            )
            # Flag if a lower-ranked Inconclusive candidate could overtake if verified
            below_inc = [
                other for other in scored[idx + 1 :]
                if other.verdict == "Inconclusive" and other.potential_if_author > sc.composite
            ]
            if below_inc:
                reason += f" Uncertainty note: {below_inc[0].candidate} (Inconclusive) could outrank if ownership is verified."
        elif sc.verdict == "Inconclusive":
            above_overtake = [
                other.candidate for other in scored[:idx]
                if other.verdict == "Author" and sc.potential_if_author > other.composite
            ]
            if above_overtake:
                uncertainty = f"if ownership were verified, could move above {above_overtake[0]}"
            else:
                uncertainty = "ownership uncertainty limits confidence relative to verified Authors"
            reason = (
                f"Inconclusive verdict (not treated as Not Author): weighted job_fit {sc.job_fit_avg:.2f}/4.00, "
                f"core skills {sc.core_skill_avg:.2f}/4.00; {uncertainty}."
            )
        else:
            reason = (
                f"Not Author verdict overrides job_fit ({sc.job_fit_avg:.2f}/4.00) "
                f"and core skills ({sc.core_skill_avg:.2f}/4.00); placed below verified and Inconclusive candidates."
            )

        ranking_items.append(RankingItem(candidate=sc.candidate, reason=to_one_line(reason)))

    return RankingReply(ranking=ranking_items)
