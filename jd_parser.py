"""
Stage 1 — JD Understanding.

Goal: turn a free-text job description into a structured RoleRequirements
object that captures *intent*, not just words: seniority, must-have vs
nice-to-have skills, domain context, and the behavioral traits a great
recruiter would silently screen for (e.g. "startup pace", "mentors juniors").

This is the single highest-leverage place to use an LLM, because JDs are
written inconsistently and a keyword parser cannot tell "5+ years
preferred" from "5+ years required", or infer that "worked at a
Series A startup that scaled to 50 engineers" implies comfort with
ambiguity and ownership.

Design: `parse_job_description()` calls `llm_extract()`, which is a thin
pluggable wrapper. If no LLM/API key is configured, it falls back to a
transparent rule-based extractor so the whole pipeline still runs
end-to-end offline/for demo purposes. Swap `llm_extract` for a real
Claude API call in production (see call_claude() below).
"""

import json
import os
import re
from typing import Optional

from models import RoleRequirements

SENIORITY_MARKERS = {
    "intern": 0, "junior": 1, "associate": 1.5, "mid": 2.5, "mid-level": 2.5,
    "senior": 5, "staff": 8, "principal": 10, "lead": 6, "manager": 6,
    "director": 10, "head": 9,
}

COMMON_SKILL_VOCAB = [
    "python", "java", "javascript", "typescript", "go", "rust", "c++", "sql",
    "react", "node.js", "kubernetes", "docker", "aws", "gcp", "azure",
    "machine learning", "deep learning", "nlp", "pytorch", "tensorflow",
    "data engineering", "spark", "airflow", "microservices", "system design",
    "product management", "figma", "sales", "salesforce", "b2b sales",
    "negotiation", "recruiting", "ats", "distributed systems", "graphql",
    "rest apis", "ci/cd", "terraform", "django", "flask", "fastapi",
]


def call_claude(system_prompt: str, user_prompt: str) -> Optional[str]:
    """Thin wrapper around the Anthropic API. Returns None (triggering the
    heuristic fallback) if no API key is configured — keeps this module
    runnable in any environment while remaining production-pluggable."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import requests
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": "claude-sonnet-4-6",
                "max_tokens": 1000,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return "".join(b.get("text", "") for b in data.get("content", []))
    except Exception:
        return None


JD_SYSTEM_PROMPT = """You are an expert technical recruiter. Extract a structured
understanding of the job description. Respond ONLY with valid JSON matching this
schema, no preamble, no markdown fences:

{
  "role_title": str,
  "seniority_level": "junior" | "mid" | "senior" | "staff" | "lead" | "director",
  "min_years_experience": number,
  "must_have_skills": [str, ...],
  "nice_to_have_skills": [str, ...],
  "domain_keywords": [str, ...],
  "behavioral_traits": [str, ...],   // implied soft skills / working-style fit, inferred from context (e.g. "thrives in ambiguity", "mentors juniors", "comfortable with on-call")
  "role_summary": str,               // 1-2 sentence plain-English distillation of what this role actually needs
  "red_flags_to_penalize": [str, ...] // patterns that would concern a recruiter for THIS role specifically
}"""


def _heuristic_extract(jd_text: str) -> RoleRequirements:
    """Transparent rule-based fallback. Not as good as an LLM but keeps
    the pipeline honest and runnable without external dependencies."""
    text_lower = jd_text.lower()

    # seniority
    seniority = "mid"
    best_marker_score = -1
    for marker, score in SENIORITY_MARKERS.items():
        if marker in text_lower and score > best_marker_score:
            seniority = marker if marker in ("junior", "senior", "staff", "lead", "director") else "mid"
            best_marker_score = score

    # years of experience
    years_match = re.search(r"(\d+)\+?\s*(?:-\s*\d+\s*)?years?", text_lower)
    min_years = float(years_match.group(1)) if years_match else SENIORITY_MARKERS.get(seniority, 2.5)

    # skills: scan vocab for mentions, split into must vs nice based on
    # proximity to "required/must" vs "nice to have/bonus/plus"
    must, nice = [], []
    nice_markers = ["nice to have", "bonus", "plus", "preferred", "a plus"]
    for skill in COMMON_SKILL_VOCAB:
        if skill in text_lower:
            idx = text_lower.find(skill)
            window = text_lower[max(0, idx - 120):idx]
            if any(m in window for m in nice_markers):
                nice.append(skill)
            else:
                must.append(skill)

    # naive domain keyword guess: capitalized multi-word phrases / industry terms
    domain_keywords = []
    for kw in ["fintech", "healthcare", "e-commerce", "gaming", "saas", "b2b",
               "b2c", "marketplace", "ai", "ml infra", "security", "logistics"]:
        if kw in text_lower:
            domain_keywords.append(kw)

    behavioral_traits = []
    if "fast-paced" in text_lower or "startup" in text_lower:
        behavioral_traits.append("comfortable with ambiguity / fast pace")
    if "mentor" in text_lower:
        behavioral_traits.append("mentors junior engineers")
    if "cross-functional" in text_lower or "stakeholder" in text_lower:
        behavioral_traits.append("strong cross-functional collaborator")
    if "own" in text_lower and ("end to end" in text_lower or "end-to-end" in text_lower):
        behavioral_traits.append("takes end-to-end ownership")

    title_match = re.search(r"^([A-Za-z0-9 /\-]{3,60})", jd_text.strip())
    role_title = title_match.group(1).strip() if title_match else "Unspecified Role"

    return RoleRequirements(
        role_title=role_title,
        seniority_level=seniority,
        min_years_experience=min_years,
        must_have_skills=sorted(set(must)),
        nice_to_have_skills=sorted(set(nice) - set(must)),
        domain_keywords=domain_keywords,
        behavioral_traits=behavioral_traits,
        role_summary=(jd_text.strip().split(".")[0][:200] + "."),
        red_flags_to_penalize=[],
    )


def parse_job_description(jd_text: str) -> RoleRequirements:
    llm_output = call_claude(JD_SYSTEM_PROMPT, jd_text)
    if llm_output:
        try:
            cleaned = llm_output.strip().strip("`")
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
            data = json.loads(cleaned)
            return RoleRequirements(**data)
        except Exception:
            pass  # fall through to heuristic
    return _heuristic_extract(jd_text)
