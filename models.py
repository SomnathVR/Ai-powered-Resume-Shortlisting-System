"""
Core data models used across the ranking pipeline.

Everything downstream (scoring, LLM re-ranking, reporting) operates on
these structured objects rather than raw text, which is what lets the
system reason about *substance* instead of doing keyword matching.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class WorkHistoryItem:
    title: str
    company: str
    start_year: int
    end_year: Optional[int]          # None = current job
    description: str = ""
    is_promotion_from_prev: bool = False

    @property
    def duration_years(self) -> float:
        end = self.end_year if self.end_year else 2026
        return max(0.1, end - self.start_year)


@dataclass
class PlatformSignals:
    """Behavioral / activity signals beyond the resume."""
    github_repos: int = 0
    github_stars: int = 0
    github_top_languages: List[str] = field(default_factory=list)
    github_recent_activity: bool = False      # committed in last 6 months
    stackoverflow_reputation: int = 0
    open_source_contributions: int = 0
    certifications: List[str] = field(default_factory=list)
    publications_or_talks: int = 0


@dataclass
class CandidateProfile:
    candidate_id: str
    name: str
    headline: str
    skills: List[str]
    work_history: List[WorkHistoryItem]
    education: str = ""
    location: str = ""
    platform: PlatformSignals = field(default_factory=PlatformSignals)
    raw_summary: str = ""   # free text: resume summary / LinkedIn about section

    @property
    def total_years_experience(self) -> float:
        return sum(w.duration_years for w in self.work_history)

    @property
    def num_jobs(self) -> int:
        return len(self.work_history)

    @property
    def avg_tenure_years(self) -> float:
        if not self.work_history:
            return 0.0
        return self.total_years_experience / self.num_jobs

    @property
    def current_title(self) -> str:
        if not self.work_history:
            return ""
        # last entry assumed most recent
        return self.work_history[-1].title


@dataclass
class RoleRequirements:
    """Structured understanding of a job description, produced by the
    JD Understanding stage (LLM-driven, see jd_parser.py)."""
    role_title: str
    seniority_level: str                # e.g. junior / mid / senior / staff / lead
    min_years_experience: float
    must_have_skills: List[str]
    nice_to_have_skills: List[str]
    domain_keywords: List[str]          # e.g. "fintech", "healthcare", "ML infra"
    behavioral_traits: List[str]        # e.g. "ownership", "mentorship", "startup pace"
    role_summary: str                   # 1-2 sentence plain-English distillation
    red_flags_to_penalize: List[str] = field(default_factory=list)


@dataclass
class ScoreBreakdown:
    semantic_fit: float
    skill_coverage: float
    experience_relevance: float
    trajectory: float
    behavioral_signals: float
    risk_penalty: float
    composite: float
    evidence: List[str] = field(default_factory=list)
    concerns: List[str] = field(default_factory=list)


@dataclass
class RankedCandidate:
    candidate: CandidateProfile
    score: ScoreBreakdown
    rank: int = 0
    llm_justification: str = ""
