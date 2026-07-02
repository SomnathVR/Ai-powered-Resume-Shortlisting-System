"""
End-to-end pipeline:

  JD text ──► jd_parser.parse_job_description() ──► RoleRequirements
                                                          │
  Candidate pool ──────────────────────────────────────► │
                                                          ▼
                              scorer.score_candidate()  (hybrid, per candidate)
                                                          │
                                        sort desc, keep top N ────► shortlist
                                                          │
                              llm_judge.llm_rerank()  (reasons over top N)
                                                          ▼
                                        final ranked shortlist + justifications

Run:  python3 main.py
Env:  export ANTHROPIC_API_KEY=sk-...   (optional — enables real LLM stages;
      without it, the pipeline runs fully on transparent heuristics)
"""

import argparse
import json

from jd_parser import parse_job_description
from scorer import score_candidate, DEFAULT_WEIGHTS
from llm_judge import llm_rerank
from models import RankedCandidate
from sample_data import SAMPLE_JD, CANDIDATES


def run_pipeline(jd_text: str, candidates, top_n: int = 5, weights=None):
    req = parse_job_description(jd_text)

    corpus_cache = {}
    scored = [
        RankedCandidate(candidate=c, score=score_candidate(req, c, weights, corpus_cache))
        for c in candidates
    ]
    scored.sort(key=lambda rc: rc.score.composite, reverse=True)
    shortlist = scored[:top_n]

    final = llm_rerank(req, shortlist)
    return req, final


def print_report(req, final):
    print("=" * 78)
    print(f"ROLE: {req.role_title}  ({req.seniority_level}, {req.min_years_experience:.0f}+ yrs)")
    print(f"Must-have: {', '.join(req.must_have_skills) or '—'}")
    print(f"Nice-to-have: {', '.join(req.nice_to_have_skills) or '—'}")
    print(f"Domain: {', '.join(req.domain_keywords) or '—'}")
    print(f"Behavioral traits sought: {', '.join(req.behavioral_traits) or '—'}")
    print(f"Summary: {req.role_summary}")
    print("=" * 78)

    for rc in final:
        c, s = rc.candidate, rc.score
        print(f"\n#{rc.rank}  {c.name}  —  {c.headline}")
        print(f"    Composite score: {s.composite:.2f}  "
              f"(semantic {s.semantic_fit:.2f} | skills {s.skill_coverage:.2f} | "
              f"exp {s.experience_relevance:.2f} | trajectory {s.trajectory:.2f} | "
              f"behavioral {s.behavioral_signals:.2f} | risk -{s.risk_penalty:.2f})")
        print(f"    {c.total_years_experience:.1f} yrs exp, current: {c.current_title}")
        print(f"    Why: {rc.llm_justification}")
        if s.concerns:
            print(f"    Watch-outs: {'; '.join(s.concerns[:2])}")


def export_json(req, final, path="shortlist.json"):
    out = {
        "role": {
            "role_title": req.role_title,
            "seniority_level": req.seniority_level,
            "min_years_experience": req.min_years_experience,
            "must_have_skills": req.must_have_skills,
            "nice_to_have_skills": req.nice_to_have_skills,
        },
        "shortlist": [
            {
                "rank": rc.rank,
                "candidate_id": rc.candidate.candidate_id,
                "name": rc.candidate.name,
                "composite_score": rc.score.composite,
                "score_breakdown": {
                    "semantic_fit": rc.score.semantic_fit,
                    "skill_coverage": rc.score.skill_coverage,
                    "experience_relevance": rc.score.experience_relevance,
                    "trajectory": rc.score.trajectory,
                    "behavioral_signals": rc.score.behavioral_signals,
                    "risk_penalty": rc.score.risk_penalty,
                },
                "evidence": rc.score.evidence,
                "concerns": rc.score.concerns,
                "justification": rc.llm_justification,
            }
            for rc in final
        ],
    }
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top_n", type=int, default=5)
    parser.add_argument("--out", type=str, default="shortlist.json")
    args = parser.parse_args()

    req, final = run_pipeline(SAMPLE_JD, CANDIDATES, top_n=args.top_n)
    print_report(req, final)
    path = export_json(req, final, args.out)
    print(f"\nFull shortlist exported to {path}")
