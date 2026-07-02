"""
Stage 3 — LLM Judge (final re-ranking + recruiter-facing justification).

Why this stage exists: the hybrid scorer in scorer.py is fast, explainable,
and good at narrowing hundreds of candidates down to a strong top-N shortlist
(e.g. top 15). But composite numeric scores can still misorder close calls —
e.g. a candidate with slightly lower skill_coverage but a clearly superior,
highly relevant career story. A recruiter would read the top handful closely
before trusting a shortlist, so we do the same: only the LLM sees a small,
already-filtered set of candidates and reasons over the full picture
(JD requirements + candidate profile + the hybrid score's own evidence/
concerns) to produce a final order and a plain-English justification per
candidate. This keeps the expensive/slow LLM call bounded to top-N instead
of running over the whole applicant pool.

Falls back to the hybrid composite order + a templated justification if no
LLM is configured, so the pipeline remains fully runnable without an API key.
"""

import json
import os
from typing import List

from models import RankedCandidate, RoleRequirements
from jd_parser import call_claude


JUDGE_SYSTEM_PROMPT = """You are a senior technical recruiter doing a final pass on a
shortlist. You will be given the job requirements and a small set of pre-screened
candidates, each with a hybrid algorithmic score breakdown (evidence + concerns).
Your job: re-rank them the way a great human recruiter would — weighing the full
picture, not just the numbers — and write a 2-3 sentence justification for each
that a recruiter could paste into an outreach note or hiring-manager summary.

Respond ONLY with valid JSON, no preamble, no markdown fences:
{
  "ranking": [
    {"candidate_id": str, "justification": str}
  ]
}
The ranking array must contain every candidate given to you, best fit first."""


def _build_judge_prompt(req: RoleRequirements, ranked: List[RankedCandidate]) -> str:
    payload = {
        "role_requirements": {
            "role_title": req.role_title,
            "seniority_level": req.seniority_level,
            "min_years_experience": req.min_years_experience,
            "must_have_skills": req.must_have_skills,
            "nice_to_have_skills": req.nice_to_have_skills,
            "domain_keywords": req.domain_keywords,
            "behavioral_traits": req.behavioral_traits,
            "role_summary": req.role_summary,
        },
        "candidates": [
            {
                "candidate_id": rc.candidate.candidate_id,
                "name": rc.candidate.name,
                "headline": rc.candidate.headline,
                "years_experience": round(rc.candidate.total_years_experience, 1),
                "current_title": rc.candidate.current_title,
                "skills": rc.candidate.skills,
                "algorithmic_composite_score": rc.score.composite,
                "score_breakdown": {
                    "semantic_fit": rc.score.semantic_fit,
                    "skill_coverage": rc.score.skill_coverage,
                    "experience_relevance": rc.score.experience_relevance,
                    "trajectory": rc.score.trajectory,
                    "behavioral_signals": rc.score.behavioral_signals,
                },
                "evidence": rc.score.evidence,
                "concerns": rc.score.concerns,
            }
            for rc in ranked
        ],
    }
    return json.dumps(payload, indent=2)


def _fallback_justification(rc: RankedCandidate) -> str:
    top_evidence = "; ".join(rc.score.evidence[:2]) or "solid overall profile match"
    concern = f" Main watch-out: {rc.score.concerns[0]}." if rc.score.concerns else ""
    return f"Ranked on composite fit ({rc.score.composite:.2f}): {top_evidence}.{concern}"


def llm_rerank(req: RoleRequirements, ranked: List[RankedCandidate]) -> List[RankedCandidate]:
    prompt = _build_judge_prompt(req, ranked)
    llm_output = call_claude(JUDGE_SYSTEM_PROMPT, prompt) if os.environ.get("ANTHROPIC_API_KEY") else None

    by_id = {rc.candidate.candidate_id: rc for rc in ranked}

    if llm_output:
        try:
            cleaned = llm_output.strip().strip("`")
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
            data = json.loads(cleaned)
            new_order = []
            for i, item in enumerate(data["ranking"], start=1):
                rc = by_id[item["candidate_id"]]
                rc.llm_justification = item["justification"]
                rc.rank = i
                new_order.append(rc)
            return new_order
        except Exception:
            pass  # fall through to heuristic ordering

    # fallback: keep composite-score order, generate templated justification
    ranked_sorted = sorted(ranked, key=lambda rc: rc.score.composite, reverse=True)
    for i, rc in enumerate(ranked_sorted, start=1):
        rc.rank = i
        rc.llm_justification = _fallback_justification(rc)
    return ranked_sorted
