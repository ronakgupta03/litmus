from __future__ import annotations

from litmus.evidence import EvidenceVault
from litmus.interview.evaluator import TurnEvaluation
from litmus.interview.planner import ProjectForensicsBundle, _extract_claimed_techs
from litmus.interview.state_machine import AI_ONLY_MIN_TURNS, InterviewStateMachine
from litmus.schemas import (
    Area,
    EvidenceItem,
    HeuristicItem,
    JobFitItem,
    ProjectVerdict,
    ReportReply,
    SkillLevel,
    SkillScore,
    SkillsBlock,
    Verdict,
)

# Calibrated heuristic thresholds (all declared verbatim in report.heuristics[])
SINGLE_COMMIT_LOC_RATIO_THRESHOLD = 0.85
CANDIDATE_COMMIT_SHARE_THRESHOLD = 0.35
THIRD_PARTY_ATTRIBUTION_THRESHOLD = 1
PROMPT_INJECTION_THRESHOLD = 1


def _paired_items(vault: EvidenceVault, eids: list[str]) -> list[EvidenceItem]:
    items = vault.hydrate(eids)
    if EvidenceVault.has_repo_evidence(items) and EvidenceVault.has_answer_evidence(items):
        return items
    return []


def _collect_heuristics(sm: InterviewStateMachine) -> list[HeuristicItem]:
    bundles = sm.ctx.project_bundles
    max_single_ratio = max(
        (b.git.single_commit_loc_ratio for b in bundles if b.git is not None),
        default=0.0,
    )
    multi_shares = [
        b.git.candidate_commit_share
        for b in bundles
        if b.git is not None and b.git.unique_author_count >= 2
    ]
    all_shares = [b.git.candidate_commit_share for b in bundles if b.git is not None]
    min_cand_share = min(multi_shares) if multi_shares else (min(all_shares) if all_shares else 1.0)

    third_party_hits = sum(
        (len(b.git.attribution_removals) if b.git else 0)
        + (len(b.code.third_party_markers) if b.code else 0)
        for b in bundles
    )
    total_injections = sm.ctx.all_injection_count + len(sm.answer_injections)
    n_turns = len(sm.turns)

    return [
        HeuristicItem(
            name="single_commit_loc_ratio",
            raw_value=round(max_single_ratio, 4),
            threshold=SINGLE_COMMIT_LOC_RATIO_THRESHOLD,
            verdict=(
                "single-commit bulk dump signal"
                if max_single_ratio >= SINGLE_COMMIT_LOC_RATIO_THRESHOLD
                else "organic multi-commit distribution"
            ),
            source="Calibrated on organic multi-commit repositories vs. single bulk-dump commits.",
        ),
        HeuristicItem(
            name="candidate_commit_share",
            raw_value=round(min_cand_share, 4),
            threshold=CANDIDATE_COMMIT_SHARE_THRESHOLD,
            verdict=(
                "partial group-project contribution"
                if multi_shares and min_cand_share < CANDIDATE_COMMIT_SHARE_THRESHOLD
                else "consistent personal commit ownership"
            ),
            source="Multi-author commit-share floor below which full-ownership resume claims require probing.",
        ),
        HeuristicItem(
            name="third_party_attribution_hits",
            raw_value=third_party_hits,
            threshold=THIRD_PARTY_ATTRIBUTION_THRESHOLD,
            verdict=(
                "third-party provenance or attribution removal detected"
                if third_party_hits >= THIRD_PARTY_ATTRIBUTION_THRESHOLD
                else "no third-party attribution conflict"
            ),
            source="Any unrelated LICENSE/package author or removed upstream copyright triggers ownership verification.",
        ),
        HeuristicItem(
            name="prompt_injection_hits",
            raw_value=total_injections,
            threshold=PROMPT_INJECTION_THRESHOLD,
            verdict=(
                "AI-reviewer manipulation directive detected and isolated"
                if total_injections >= PROMPT_INJECTION_THRESHOLD
                else "no prompt-injection directives detected"
            ),
            source="Security policy: meta-instructions in repos, commits, or answers are flagged and ignored.",
        ),
        HeuristicItem(
            name="ai_only_min_turns",
            raw_value=n_turns,
            threshold=AI_ONLY_MIN_TURNS,
            verdict=(
                "minimum 4-area coverage turn budget reached"
                if n_turns >= AI_ONLY_MIN_TURNS
                else "below minimum 4-area turn budget"
            ),
            source="Minimum turns needed to cover ownership, understanding, design_reasoning, and job_fit before early stop.",
        ),
    ]


def _has_hard_provenance_fraud(bundle: ProjectForensicsBundle) -> bool:
    if bundle.git:
        if (
            bundle.git.unique_author_count >= 2
            and bundle.git.candidate_commit_share < CANDIDATE_COMMIT_SHARE_THRESHOLD
            and bundle.contradicted_count >= 1
        ):
            return True
        if bundle.git.attribution_removals:
            return True
    if bundle.code and bundle.code.third_party_markers:
        return True
    if bundle.contradicted_count >= 2:
        return True
    return False


def _has_bulk_dump_flag(bundle: ProjectForensicsBundle) -> bool:
    return bool(
        bundle.git
        and bundle.git.single_commit_loc_ratio >= SINGLE_COMMIT_LOC_RATIO_THRESHOLD
        and bundle.git.total_lines_added >= 300
        and bundle.git.total_commits <= 3
    )


def _judge_project(
    bundle: ProjectForensicsBundle,
    proj_turns: list[TurnEvaluation],
    vault: EvidenceVault,
) -> ProjectVerdict:
    if not proj_turns:
        return ProjectVerdict(name=bundle.project_name, repo=bundle.repo_name, verdict="Inconclusive", evidence=[])

    verified_turns = [t for t in proj_turns if t.outcome == "verified"]
    contradicted_turns = [t for t in proj_turns if t.outcome == "contradicted"]
    weak_turns = [t for t in proj_turns if t.outcome in ("vague", "empty", "injection_only")]
    hard_fraud = _has_hard_provenance_fraud(bundle)
    bulk_dump = _has_bulk_dump_flag(bundle)

    # Conservative asymmetry: Not Author requires BOTH forensic signal + conversation failure/contradiction
    if contradicted_turns and (hard_fraud or bulk_dump or len(verified_turns) == 0):
        eids = [eid for t in contradicted_turns for eid in t.evidence_ids]
        paired = _paired_items(vault, eids)
        if paired:
            return ProjectVerdict(
                name=bundle.project_name,
                repo=bundle.repo_name,
                verdict="Not Author",
                evidence=paired[:4],
            )

    if (hard_fraud or bulk_dump) and len(weak_turns) >= 2 and len(verified_turns) == 0:
        eids = [eid for t in weak_turns for eid in t.evidence_ids]
        paired = _paired_items(vault, eids)
        if paired:
            return ProjectVerdict(
                name=bundle.project_name,
                repo=bundle.repo_name,
                verdict="Not Author",
                evidence=paired[:4],
            )

    # Genuine Author: verified code-grounded answers with no hard unresolved provenance fraud
    # (A pure squashed/bulk commit without third-party markers can still earn Author if >=2 turns verify mastery!)
    min_verified = 2 if bulk_dump else 1
    if len(verified_turns) >= min_verified and not contradicted_turns and not hard_fraud:
        eids = [eid for t in verified_turns for eid in t.evidence_ids]
        paired = _paired_items(vault, eids)
        if paired:
            return ProjectVerdict(
                name=bundle.project_name,
                repo=bundle.repo_name,
                verdict="Author",
                evidence=paired[:4],
            )

    # Mixed or thin evidence -> Inconclusive (never guess!)
    all_eids = [eid for t in proj_turns for eid in t.evidence_ids]
    return ProjectVerdict(
        name=bundle.project_name,
        repo=bundle.repo_name,
        verdict="Inconclusive",
        evidence=vault.hydrate(all_eids)[:4],
    )


def _skill_score_for_area(
    area: Area,
    sm: InterviewStateMachine,
    overall_verdict: Verdict,
) -> SkillScore:
    vault = sm.ctx.vault
    # If candidate was contradicted on ownership, do NOT assign an ownership skill level
    if area == "ownership" and overall_verdict == "Not Author":
        own_turns = [t for t in sm.turns if t.outcome == "contradicted"]
        eids = [eid for t in own_turns for eid in t.evidence_ids]
        return SkillScore(level=None, evidence=vault.hydrate(eids)[:4])

    lvl = sm.area_levels.get(area)
    eids = list(sm.area_evidence.get(area, []))

    # Cross-area support: if ownership wasn't directly probed as a separate area,
    # verified understanding/design turns with no severe forensic flags support conservative ownership Level 2
    if area == "ownership" and lvl is None and overall_verdict == "Author":
        verified_turns = [t for t in sm.turns if t.outcome == "verified"]
        if verified_turns:
            lvl = min(2, max((t.demonstrated_level or 1) for t in verified_turns))
            eids = [eid for t in verified_turns for eid in t.evidence_ids]

    if lvl is not None:
        paired = _paired_items(vault, eids)
        if paired:
            clamped: SkillLevel = max(1, min(4, int(lvl)))  # type: ignore[assignment]
            return SkillScore(level=clamped, evidence=paired[:4])

    return SkillScore(level=None, evidence=[])


def _compute_job_fit(sm: InterviewStateMachine) -> list[JobFitItem]:
    vault = sm.ctx.vault
    verified_by_repo: dict[str, list[TurnEvaluation]] = {}
    for t in sm.turns:
        if t.outcome == "verified" and t.repo:
            verified_by_repo.setdefault(t.repo, []).append(t)

    items: list[JobFitItem] = []
    for req in sm.ctx.parsed_jd.requirements:
        direct_lvl = sm.jd_req_levels.get(req.requirement)
        direct_eids = list(sm.jd_req_evidence.get(req.requirement, []))

        if direct_lvl is not None:
            paired = _paired_items(vault, direct_eids)
            if paired:
                clamped: SkillLevel = max(1, min(4, int(direct_lvl)))  # type: ignore[assignment]
                items.append(JobFitItem(requirement=req.requirement, level=clamped, evidence=paired[:4]))
                continue

        # Indirect verification: if a verified project cleanly implements the requirement's core tech
        req_techs = _extract_claimed_techs(req.text)
        best_indirect_lvl: int | None = None
        best_indirect_eids: list[str] = []
        for b in sm.ctx.project_bundles:
            if not b.repo_name or b.repo_name not in verified_by_repo or b.code is None:
                continue
            vturns = verified_by_repo[b.repo_name]
            tech_ok = bool(req_techs and any(t in b.code.detected_technologies for t in req_techs))
            low_req = req.text.lower()
            struct_ok = (
                ("test" in low_req and bool(b.code.test_files))
                or ("git" in low_req and b.git is not None and b.git.total_commits >= 4 and not _has_hard_provenance_fraud(b))
                or ("program" in low_req and len(b.code.source_files) >= 2)
                or ("design" in low_req and any(t.area == "design_reasoning" for t in vturns))
            )
            if tech_ok or (not req_techs and struct_ok):
                cand_lvl = min(2, max((t.demonstrated_level or 1) for t in vturns))
                cand_eids = [eid for t in vturns for eid in t.evidence_ids]
                jd_eids = sm.ctx.jd_requirement_eids.get(req.requirement, [])
                merged = [*jd_eids[:1], *cand_eids]
                if best_indirect_lvl is None or cand_lvl > best_indirect_lvl:
                    best_indirect_lvl = cand_lvl
                    best_indirect_eids = merged

        if best_indirect_lvl is not None:
            paired = _paired_items(vault, best_indirect_eids)
            if paired:
                clamped_ind: SkillLevel = max(1, min(4, int(best_indirect_lvl)))  # type: ignore[assignment]
                items.append(JobFitItem(requirement=req.requirement, level=clamped_ind, evidence=paired[:4]))
                continue

        items.append(JobFitItem(requirement=req.requirement, level=None, evidence=[]))

    return items


def generate_report(sm: InterviewStateMachine) -> ReportReply:
    """Produce the final conservative, paired-evidence report with declared heuristics."""
    vault = sm.ctx.vault
    heuristics = _collect_heuristics(sm)

    # Hard 0-turn edge case: always Inconclusive & null levels (0 errors, 0 warnings)
    if not sm.turns:
        return ReportReply(
            verdict="Inconclusive",
            evidence=[],
            summary=(
                "Zero interview turns were recorded; overall and per-project verdicts remain Inconclusive "
                "and all skill and job-fit levels are null because no areas were covered in conversation."
            ),
            projects=[
                ProjectVerdict(name=b.project_name, repo=b.repo_name, verdict="Inconclusive", evidence=[])
                for b in sm.ctx.project_bundles
            ],
            skills=SkillsBlock(
                ownership=SkillScore(level=None, evidence=[]),
                understanding=SkillScore(level=None, evidence=[]),
                design_reasoning=SkillScore(level=None, evidence=[]),
            ),
            job_fit=[
                JobFitItem(requirement=req.requirement, level=None, evidence=[])
                for req in sm.ctx.parsed_jd.requirements
            ],
            heuristics=heuristics,
        )

    # 1. Per-project verdicts
    project_verdicts: list[ProjectVerdict] = []
    for b in sm.ctx.project_bundles:
        pturns = [
            t for t in sm.turns
            if (b.repo_name and t.repo == b.repo_name) or (t.project and t.project == b.project_name)
        ]
        project_verdicts.append(_judge_project(b, pturns, vault))

    # 2. Overall verdict (conservative asymmetry)
    not_author_projs = [pv for pv in project_verdicts if pv.verdict == "Not Author"]
    author_projs = [pv for pv in project_verdicts if pv.verdict == "Author"]
    verified_turns = [t for t in sm.turns if t.outcome == "verified"]
    contradicted_turns = [t for t in sm.turns if t.outcome == "contradicted"]

    overall_verdict: Verdict = "Inconclusive"
    overall_evidence: list[EvidenceItem] = []

    if not_author_projs:
        combined = [ev for pv in not_author_projs for ev in pv.evidence]
        if EvidenceVault.has_repo_evidence(combined) and EvidenceVault.has_answer_evidence(combined):
            overall_verdict = "Not Author"
            overall_evidence = combined[:4]
    elif author_projs and not contradicted_turns and len(verified_turns) >= 1:
        combined = [ev for pv in author_projs for ev in pv.evidence]
        if EvidenceVault.has_repo_evidence(combined) and EvidenceVault.has_answer_evidence(combined):
            overall_verdict = "Author"
            overall_evidence = combined[:4]

    if overall_verdict == "Inconclusive":
        all_eids = [eid for t in sm.turns for eid in t.evidence_ids]
        overall_evidence = vault.hydrate(all_eids)[:4]

    # 3. Skill levels & job fit
    skills = SkillsBlock(
        ownership=_skill_score_for_area("ownership", sm, overall_verdict),
        understanding=_skill_score_for_area("understanding", sm, overall_verdict),
        design_reasoning=_skill_score_for_area("design_reasoning", sm, overall_verdict),
    )
    job_fit = _compute_job_fit(sm)

    # 4. Plain-English summary explaining verdict & any null levels
    null_skills = [
        name for name, sc in (
            ("ownership", skills.ownership),
            ("understanding", skills.understanding),
            ("design_reasoning", skills.design_reasoning),
        )
        if sc.level is None
    ]
    null_jf_count = sum(1 for jf in job_fit if jf.level is None)
    null_note = ""
    if null_skills or null_jf_count:
        reasons = (
            "candidate did not reach level 1 on probed areas or evidence was contradicted"
            if contradicted_turns or len(verified_turns) == 0
            else "those areas or requirements were not covered deeply enough in conversation"
        )
        null_note = (
            f" Null levels ({', '.join(null_skills) or 'none'} skills; "
            f"{null_jf_count}/{len(job_fit)} job-fit items) reflect that {reasons}."
        )

    inj_note = (
        f" Ignored {sm.ctx.all_injection_count + len(sm.answer_injections)} prompt-injection attempt(s)."
        if (sm.ctx.all_injection_count + len(sm.answer_injections)) > 0
        else ""
    )
    summary = (
        f"Overall verdict: {overall_verdict} after {len(sm.turns)} interview turn(s) "
        f"({len(verified_turns)} verified, {len(contradicted_turns)} contradicted).{null_note}{inj_note}"
    )

    return ReportReply(
        verdict=overall_verdict,
        evidence=overall_evidence,
        summary=summary,
        projects=project_verdicts,
        skills=skills,
        job_fit=job_fit,
        heuristics=heuristics,
    )
