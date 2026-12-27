from __future__ import annotations

from litmus.config import LitmusConfig
from litmus.interview.planner import PreparedContext, prepare_interview
from litmus.interview.ranker import rank_candidates
from litmus.interview.reporter import generate_report
from litmus.interview.state_machine import InterviewStateMachine
from litmus.llm import LocalLLM, build_llm
from litmus.schemas import (
    NoteItem,
    NotesReply,
    ProjectVerdict,
    ReportReply,
    SkillScore,
    SkillsBlock,
    SuggestionReply,
    to_harness_dict,
)


class LitmusCopilot:
    """7-method harness adapter for the Litmus AI Interview Engine."""

    def __init__(self, config: LitmusConfig | None = None, llm: LocalLLM | None = None) -> None:
        # Never open thread-affine handles here; harness runs methods on a worker thread.
        self._config = config or LitmusConfig.from_env()
        self._llm = llm
        self._mode: str = "copilot"
        self._ctx: PreparedContext | None = None
        self._sm: InterviewStateMachine | None = None
        self._projects: list[dict] = []

    def _get_llm(self) -> LocalLLM:
        if self._llm is None:
            self._llm = build_llm(self._config)
        return self._llm

    def start(
        self,
        resume: dict,
        repos: list[dict],
        job_description: dict,
        build_results: list[dict],
        mode: str,
    ) -> dict:
        self._mode = mode
        llm = self._get_llm()
        llm.clear_prefix()
        self._ctx = prepare_interview(
            resume=resume,
            repos=repos,
            job_description=job_description,
            build_results=build_results,
            mode=mode,
            config=self._config,
            llm=llm,
        )
        self._sm = InterviewStateMachine(self._ctx, llm, self._config)
        self._projects = [
            {"name": b.project_name, "repo": b.repo_name, "build_status": b.build_status}
            for b in self._ctx.project_bundles
        ]
        return to_harness_dict(self._ctx.brief)

    def suggest(self) -> dict:
        if self._sm is None:
            return to_harness_dict(SuggestionReply(question=None, reason="Interview has not started."))
        return to_harness_dict(self._sm.suggest())

    def asked(self, question: str) -> dict:
        if self._sm is not None:
            self._sm.asked(question)
        return {}

    def record(self, candidate_answer: str) -> dict:
        if self._sm is None:
            raise RuntimeError("record() called before start()")
        return to_harness_dict(self._sm.record(candidate_answer))

    def notes(self) -> dict:
        if self._sm is None:
            return to_harness_dict(NotesReply(verified=[], contradicted=[], unclear=[NoteItem(text="Not started.", evidence=[])]))
        return to_harness_dict(self._sm.notes())

    def report(self) -> dict:
        if self._sm is not None:
            return to_harness_dict(generate_report(self._sm))
        null_skill = SkillScore(level=None, evidence=[])
        fallback = ReportReply(
            verdict="Inconclusive",
            evidence=[],
            summary="Interview was not started; verdict is Inconclusive and all skill levels are null.",
            projects=[
                ProjectVerdict(name=p["name"], repo=p["repo"], verdict="Inconclusive", evidence=[])
                for p in self._projects
            ],
            skills=SkillsBlock(ownership=null_skill, understanding=null_skill, design_reasoning=null_skill),
            job_fit=[],
            heuristics=[],
        )
        return to_harness_dict(fallback)

    def rank(self, job_description: dict, reports: list[dict]) -> dict:
        return to_harness_dict(rank_candidates(job_description, reports))
