from __future__ import annotations

from litmus.config import LitmusConfig
from litmus.llm import LocalLLM, build_llm
from litmus.schemas import (
    BriefReply,
    FeedbackReply,
    NoteItem,
    NotesReply,
    PlanItem,
    ProjectBrief,
    ProjectVerdict,
    RankingItem,
    RankingReply,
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
        self._projects: list[dict] = []
        self._turns: list[dict] = []
        self._pending_question: str | None = None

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
        del resume, job_description
        self._mode = mode
        self._turns = []
        self._pending_question = None

        build_by_repo = {b["repo"]: b["status"] for b in build_results}
        self._projects = []
        project_briefs: list[ProjectBrief] = []

        for repo in repos:
            name = repo["name"]
            status = build_by_repo.get(name, "unknown")
            self._projects.append({"name": name, "repo": name, "build_status": status})
            project_briefs.append(
                ProjectBrief(
                    name=name,
                    repo=name,
                    overview=f"Repository '{name}' loaded for Phase 1 skeleton verification.",
                    relevance="Pending Phase 3 job-description relevance analysis.",
                    build_status=status,  # type: ignore[arg-type]
                    claims=[],
                    statements=[],
                )
            )

        plan = [
            PlanItem(area="ownership", focus="Verify authorship and commit history."),
            PlanItem(area="understanding", focus="Verify how core components work."),
            PlanItem(area="design_reasoning", focus="Probe architectural trade-offs."),
            PlanItem(area="job_fit", focus="Evaluate concrete job description requirements."),
        ]
        brief = BriefReply(
            summary=f"Phase 1 skeleton prepared {len(project_briefs)} repository project(s) in {mode} mode.",
            projects=project_briefs,
            plan=plan,
        )
        return to_harness_dict(brief)

    def suggest(self) -> dict:
        if self._mode == "ai_only" and len(self._turns) >= 1:
            return to_harness_dict(
                SuggestionReply(
                    question=None,
                    reason="Phase 1 skeleton completed its single probe turn in ai_only mode.",
                )
            )
        target = self._projects[0]["name"] if self._projects else "your primary project"
        return to_harness_dict(
            SuggestionReply(
                question=f"In a few sentences, what does {target} do and what part did you build?",
                reason="Opening level-1 understanding and ownership probe.",
                area="understanding",
                project=target,
            )
        )

    def asked(self, question: str) -> dict:
        self._pending_question = question
        return {}

    def record(self, candidate_answer: str) -> dict:
        turn_num = len(self._turns) + 1
        self._turns.append(
            {
                "turn": turn_num,
                "question": self._pending_question or "",
                "answer": candidate_answer,
            }
        )
        self._pending_question = None
        word_count = len(candidate_answer.split())
        feedback = FeedbackReply(
            assessment=f"Turn {turn_num} recorded ({word_count} words); Phase 4 will grade technical accuracy.",
            follow_up=None,
        )
        return to_harness_dict(feedback)

    def notes(self) -> dict:
        unclear = [
            NoteItem(text="Awaiting Phase 2-4 forensics and answer evaluation.", evidence=[])
        ]
        return to_harness_dict(NotesReply(verified=[], contradicted=[], unclear=unclear))

    def report(self) -> dict:
        project_verdicts = [
            ProjectVerdict(
                name=p["name"],
                repo=p["repo"],
                verdict="Inconclusive",
                evidence=[],
            )
            for p in self._projects
        ]
        null_skill = SkillScore(level=None, evidence=[])
        report = ReportReply(
            verdict="Inconclusive",
            evidence=[],
            summary=(
                "Insufficient evidence in Phase 1 skeleton; all verdicts remain Inconclusive "
                "and all skill levels are null until forensics and grading are wired."
            ),
            projects=project_verdicts,
            skills=SkillsBlock(
                ownership=null_skill,
                understanding=null_skill,
                design_reasoning=null_skill,
            ),
            job_fit=[],
            heuristics=[],
        )
        return to_harness_dict(report)

    def rank(self, job_description: dict, reports: list[dict]) -> dict:
        del job_description
        ordered = sorted(reports, key=lambda r: r["candidate"])
        items = [
            RankingItem(
                candidate=entry["candidate"],
                reason=(
                    f"Phase 1 deterministic baseline order; verdict is "
                    f"{entry.get('report', {}).get('verdict', 'Inconclusive')}."
                ),
            )
            for entry in ordered
        ]
        return to_harness_dict(RankingReply(ranking=items))
