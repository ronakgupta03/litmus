from __future__ import annotations

from litmus.config import LitmusConfig
from litmus.evidence import EvidenceVault
from litmus.forensics.injection_guard import InjectionHit
from litmus.interview.evaluator import TurnEvaluation, evaluate_answer
from litmus.interview.planner import PreparedContext, ProbeTarget
from litmus.llm.base import LocalLLM
from litmus.schemas import (
    Area,
    FeedbackReply,
    NoteItem,
    NotesReply,
    SuggestionReply,
    to_one_line,
)

AI_ONLY_MIN_TURNS = 4
_ALL_AREAS: tuple[Area, ...] = ("ownership", "understanding", "design_reasoning", "job_fit")


class InterviewStateMachine:
    """Deterministic adaptive controller for suggest -> asked -> record -> notes."""

    def __init__(self, ctx: PreparedContext, llm: LocalLLM, config: LitmusConfig) -> None:
        self.ctx = ctx
        self.llm = llm
        self.config = config

        self.turns: list[TurnEvaluation] = []
        self.answer_injections: list[InjectionHit] = []
        self.area_levels: dict[Area, int | None] = {a: None for a in _ALL_AREAS}
        self.area_evidence: dict[Area, list[str]] = {a: [] for a in _ALL_AREAS}
        self.jd_req_levels: dict[str, int | None] = {r.requirement: None for r in ctx.parsed_jd.requirements}
        self.jd_req_evidence: dict[str, list[str]] = {r.requirement: [] for r in ctx.parsed_jd.requirements}

        self._used_probes: set[tuple[str, str, str]] = set()
        self._follow_up_depth: dict[tuple[str, str, str], int] = {}
        self._last_suggested_question: str | None = None
        self._last_suggested_probe: ProbeTarget | None = None
        self._pending_follow_up: tuple[str, ProbeTarget] | None = None
        self._active_question: str | None = None
        self._active_probe: ProbeTarget | None = None

    @staticmethod
    def _probe_key(probe: ProbeTarget) -> tuple[str, str, str]:
        return (probe.project, probe.area, probe.topic)

    def _covered_areas(self) -> set[Area]:
        return {t.area for t in self.turns if t.outcome in ("verified", "contradicted", "partial")}

    def _probed_projects(self) -> set[str]:
        return {t.project for t in self.turns if t.project}

    def _should_stop_ai_only(self) -> tuple[bool, str]:
        n_turns = len(self.turns)
        if n_turns >= self.config.max_questions:
            return True, "Reached the 10-question interview limit."
        if self.ctx.mode != "ai_only":
            return False, ""

        repo_projects = {b.project_name for b in self.ctx.project_bundles if b.repo_name is not None}
        if not repo_projects and n_turns >= max(1, len(self.ctx.probes)):
            return True, "Completed available probes for a candidate with no linked repositories."

        if n_turns < AI_ONLY_MIN_TURNS:
            return False, ""

        # Don't stop while an unresolved drill-down follow-up is queued
        if self._pending_follow_up is not None and n_turns < self.config.max_questions - 1:
            return False, ""

        all_projects_probed = repo_projects.issubset(self._probed_projects())
        covered = self._covered_areas()
        contradicted_ownership = sum(
            1 for t in self.turns if t.area == "ownership" and t.outcome == "contradicted"
        )

        if all_projects_probed and set(_ALL_AREAS).issubset(covered):
            return True, "Collected sufficient code-backed evidence across all projects and all four skill areas."
        if all_projects_probed and contradicted_ownership >= 2 and n_turns >= AI_ONLY_MIN_TURNS:
            return True, "Conclusive ownership contradictions verified across probed projects."
        if not self._next_unused_probe() and self._pending_follow_up is None:
            return True, "Completed all planned code and job-requirement probes."
        return False, ""

    def _next_unused_probe(self) -> ProbeTarget | None:
        covered_areas = self._covered_areas()
        probed_projects = self._probed_projects()
        candidates: list[tuple[int, int, ProbeTarget]] = []

        for idx, probe in enumerate(self.ctx.probes):
            if self._probe_key(probe) in self._used_probes:
                continue
            score = probe.priority
            if probe.area not in covered_areas:
                score += 45
            if probe.project and probe.project not in probed_projects:
                score += 35
            candidates.append((-score, idx, probe))

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[0][2]

    def suggest(self) -> SuggestionReply:
        if len(self.turns) >= self.config.max_questions:
            self._last_suggested_question = None
            self._last_suggested_probe = None
            return SuggestionReply(
                question=None,
                reason="Maximum of 10 questions reached; ready to produce the final report.",
            )

        should_stop, stop_reason = self._should_stop_ai_only()
        if should_stop:
            self._last_suggested_question = None
            self._last_suggested_probe = None
            return SuggestionReply(question=None, reason=to_one_line(stop_reason))

        # 1. Serve queued follow-up when previous answer was vague/partial/contradicted
        if self._pending_follow_up is not None:
            fu_q, fu_probe = self._pending_follow_up
            self._last_suggested_question = to_one_line(fu_q)
            self._last_suggested_probe = fu_probe
            ev_items = self.ctx.vault.hydrate(fu_probe.anchor_eids)
            return SuggestionReply(
                question=self._last_suggested_question,
                reason=to_one_line(f"Follow-up on {fu_probe.area}: previous answer lacked concrete code specifics."),
                area=fu_probe.area,
                project=fu_probe.project,
                evidence=ev_items if ev_items else None,
            )

        # 2. Pick highest-priority uncovered probe across projects and the 4 skill areas
        probe = self._next_unused_probe()
        if probe is None:
            self._last_suggested_question = None
            self._last_suggested_probe = None
            return SuggestionReply(
                question=None,
                reason="All planned code, git, and job-fit probes have been covered.",
            )

        self._last_suggested_question = to_one_line(probe.suggested_question)
        self._last_suggested_probe = probe
        ev_items = self.ctx.vault.hydrate(probe.anchor_eids)
        return SuggestionReply(
            question=self._last_suggested_question,
            reason=to_one_line(probe.rationale),
            area=probe.area,
            project=probe.project,
            evidence=ev_items if ev_items else None,
        )

    def asked(self, question: str) -> None:
        """Lock in the actual question asked (adapts seamlessly if interviewer went off-script)."""
        clean_q = to_one_line(question) if question.strip() else ""
        self._active_question = clean_q

        if (
            self._last_suggested_question
            and clean_q == self._last_suggested_question
            and self._last_suggested_probe is not None
        ):
            self._active_probe = self._last_suggested_probe
            self._used_probes.add(self._probe_key(self._active_probe))
            # Clear pending follow-up if it was just asked
            if self._pending_follow_up and to_one_line(self._pending_follow_up[0]) == clean_q:
                self._pending_follow_up = None
        else:
            # Human interviewer asked a custom / edited question -> retrieve matching code chunks dynamically
            self._pending_follow_up = None
            hits = self.ctx.retriever.query(clean_q, top_k=3)
            anchors = tuple(h.chunk.evidence_id for h in hits if h.chunk.evidence_id)
            repo = hits[0].chunk.repo if hits else None
            project = next((b.project_name for b in self.ctx.project_bundles if b.repo_name == repo), None)
            if project is None and self.ctx.project_bundles:
                project = self.ctx.project_bundles[0].project_name
            area: Area = (
                self._last_suggested_probe.area
                if (self._last_suggested_probe and repo == self._last_suggested_probe.repo)
                else "understanding"
            )
            self._active_probe = ProbeTarget(
                project=project or "candidate project",
                repo=repo,
                area=area,
                target_level=2,
                topic="Interviewer custom question",
                anchor_eids=anchors,
                priority=50,
                rationale="Adapted to interviewer's custom question.",
                suggested_question=clean_q,
            )

    def record(self, candidate_answer: str) -> FeedbackReply:
        turn_num = len(self.turns) + 1
        actual_question = self._active_question or (self._last_suggested_question or "")
        ev = evaluate_answer(
            turn=turn_num,
            question=actual_question,
            answer=candidate_answer,
            active_probe=self._active_probe,
            ctx=self.ctx,
            llm=self.llm,
            config=self.config,
        )
        self.turns.append(ev)
        if ev.injection_hits:
            self.answer_injections.extend(ev.injection_hits)

        # Update area skill levels & evidence ledgers
        if ev.demonstrated_level is not None and ev.outcome in ("verified", "partial"):
            prev = self.area_levels[ev.area]
            if prev is None or ev.demonstrated_level > prev:
                self.area_levels[ev.area] = ev.demonstrated_level
            for eid in ev.evidence_ids:
                if eid not in self.area_evidence[ev.area]:
                    self.area_evidence[ev.area].append(eid)
        elif ev.outcome == "contradicted":
            for eid in ev.evidence_ids:
                if eid not in self.area_evidence[ev.area]:
                    self.area_evidence[ev.area].append(eid)

        # Update JD requirement coverage if this turn addressed a concrete JD requirement
        if ev.jd_requirement and ev.jd_requirement in self.jd_req_levels:
            if ev.demonstrated_level is not None and ev.outcome in ("verified", "partial"):
                prev_r = self.jd_req_levels[ev.jd_requirement]
                if prev_r is None or ev.demonstrated_level > prev_r:
                    self.jd_req_levels[ev.jd_requirement] = ev.demonstrated_level
            for eid in ev.evidence_ids:
                if eid not in self.jd_req_evidence[ev.jd_requirement]:
                    self.jd_req_evidence[ev.jd_requirement].append(eid)

        # Queue follow-up (at most 1 drill-down per probe so we don't loop endlessly)
        if ev.follow_up and self._active_probe is not None:
            pkey = self._probe_key(self._active_probe)
            depth = self._follow_up_depth.get(pkey, 0)
            if depth < 1:
                self._follow_up_depth[pkey] = depth + 1
                self._pending_follow_up = (ev.follow_up, self._active_probe)
            else:
                self._pending_follow_up = None
        else:
            self._pending_follow_up = None

        self._active_question = None
        self._active_probe = None

        hydrated_ev = self.ctx.vault.hydrate(ev.evidence_ids)
        return FeedbackReply(
            assessment=ev.assessment,
            follow_up=ev.follow_up,
            evidence=hydrated_ev if hydrated_ev else None,
        )

    def notes(self) -> NotesReply:
        """Build glanceable live notes with strict 0-warning repo+conversation evidence pairing."""
        verified: list[NoteItem] = []
        contradicted: list[NoteItem] = []
        unclear: list[NoteItem] = []

        has_turns = len(self.turns) > 0

        if not has_turns:
            # Before turn 1: surface pre-interview static claim checks & open probes cleanly
            for b in self.ctx.project_bundles:
                for c in b.claims:
                    if c.status == "verified" and EvidenceVault.has_repo_evidence(c.evidence):
                        verified.append(NoteItem(text=f"[Pre-interview] {b.project_name}: {c.claim[:120]}", evidence=c.evidence))
                    elif c.status == "contradicted" and EvidenceVault.has_repo_evidence(c.evidence):
                        contradicted.append(NoteItem(text=f"[Pre-interview] {b.project_name}: {c.claim[:120]}", evidence=c.evidence))
                unclear.append(
                    NoteItem(
                        text=f"Awaiting candidate discussion on {b.project_name} ownership and design trade-offs.",
                        evidence=[],
                    )
                )
            return NotesReply(verified=verified, contradicted=contradicted, unclear=unclear)

        # After turn 1+: every verified/contradicted note MUST pair BOTH repo + answer evidence!
        for t in self.turns:
            items = self.ctx.vault.hydrate(t.evidence_ids)
            has_pair = EvidenceVault.has_repo_evidence(items) and EvidenceVault.has_answer_evidence(items)
            if t.note_bucket == "verified" and has_pair:
                verified.append(NoteItem(text=t.note_text, evidence=items))
            elif t.note_bucket == "contradicted" and has_pair:
                contradicted.append(NoteItem(text=t.note_text, evidence=items))
            else:
                unclear.append(NoteItem(text=t.note_text, evidence=items))

        # Remind interviewer of still-uncovered skill areas
        missing_areas = [a for a in _ALL_AREAS if a not in self._covered_areas()]
        if missing_areas:
            unclear.append(
                NoteItem(
                    text=f"Areas still needing deeper verification: {', '.join(missing_areas)}.",
                    evidence=[],
                )
            )

        return NotesReply(verified=verified, contradicted=contradicted, unclear=unclear)
