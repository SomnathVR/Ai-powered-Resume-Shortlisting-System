"""
Stage 2 — Hybrid Multi-Signal Scoring.

Ranks candidates using FIVE independent signals, each of which a human
recruiter implicitly weighs, then combines them into a weighted composite.
No single signal can dominate: a candidate can't win purely on keyword
density (semantic_fit) or purely on years of experience.

Signals:
  1. semantic_fit        — does the candidate's overall narrative match the
                            role's narrative? (embedding/TF-IDF cosine sim
                            between JD text and candidate summary+history)
  2. skill_coverage       — weighted must-have / nice-to-have skill overlap,
                            with fuzzy/synonym matching (not exact string match)
  3. experience_relevance — years of experience AND how relevant that
                            experience is to the role's domain, with a
                            decay for stale/irrelevant experience
  4. trajectory           — career growth signal: promotions, increasing
                            scope, tenure stability vs. job-hopping
  5. behavioral_signals   — platform activity relevant to the role (GitHub
                            activity in the right stack, certifications,
                            OSS contributions, community engagement)

Plus a risk_penalty for patterns a recruiter would flag (unexplained gaps,
severe title/seniority mismatch, extremely short average tenure).

Weights are configurable per role archetype (e.g. weight skill_coverage
higher for a niche infra role, weight trajectory higher for a leadership
hire).
"""

from dataclasses import dataclass
from typing import List, Dict
from difflib import SequenceMatcher

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from models import CandidateProfile, RoleRequirements, ScoreBreakdown


DEFAULT_WEIGHTS = {
    "semantic_fit": 0.20,
    "skill_coverage": 0.30,
    "experience_relevance": 0.20,
    "trajectory": 0.15,
    "behavioral_signals": 0.15,
}

# lightweight synonym map so "node.js" matches "nodejs", "ml" matches
# "machine learning", etc. In production this would be a learned/embedded
# similarity rather than a hardcoded map.
SYNONYMS = {
    "node.js": ["nodejs", "node"],
    "machine learning": ["ml"],
    "deep learning": ["dl"],
    "natural language processing": ["nlp"],
    "kubernetes": ["k8s"],
    "javascript": ["js"],
    "typescript": ["ts"],
    "amazon web services": ["aws"],
    "google cloud platform": ["gcp"],
    "continuous integration": ["ci/cd", "ci", "cd"],
}


def _fuzzy_skill_match(skill: str, candidate_skills: List[str]) -> float:
    """Returns best match score in [0,1] for `skill` against candidate's
    skill list, using synonym expansion + fuzzy string similarity."""
    skill_l = skill.lower().strip()
    candidates_expanded = set(s.lower().strip() for s in candidate_skills)
    aliases = {skill_l} | set(SYNONYMS.get(skill_l, []))
    for canonical, alts in SYNONYMS.items():
        if skill_l in alts:
            aliases.add(canonical)

    best = 0.0
    for cs in candidates_expanded:
        for alias in aliases:
            if alias == cs:
                return 1.0
            ratio = SequenceMatcher(None, alias, cs).ratio()
            best = max(best, ratio)
    return best if best > 0.75 else 0.0  # threshold out noisy fuzzy matches


def score_skill_coverage(req: RoleRequirements, cand: CandidateProfile) -> (float, List[str], List[str]):
    evidence, concerns = [], []
    if not req.must_have_skills and not req.nice_to_have_skills:
        return 0.5, evidence, concerns

    must_hits = 0.0
    for skill in req.must_have_skills:
        m = _fuzzy_skill_match(skill, cand.skills)
        must_hits += m
        if m > 0.75:
            evidence.append(f"Has must-have skill: {skill}")
        else:
            concerns.append(f"Missing must-have skill: {skill}")

    nice_hits = 0.0
    for skill in req.nice_to_have_skills:
        m = _fuzzy_skill_match(skill, cand.skills)
        nice_hits += m
        if m > 0.75:
            evidence.append(f"Has nice-to-have skill: {skill}")

    must_score = must_hits / len(req.must_have_skills) if req.must_have_skills else 1.0
    nice_score = nice_hits / len(req.nice_to_have_skills) if req.nice_to_have_skills else 0.5

    # must-haves dominate: 80/20 split
    coverage = 0.8 * must_score + 0.2 * nice_score
    return coverage, evidence, concerns


def score_experience_relevance(req: RoleRequirements, cand: CandidateProfile) -> (float, List[str], List[str]):
    evidence, concerns = [], []
    years = cand.total_years_experience
    years_score = min(1.0, years / max(req.min_years_experience, 0.5))
    if years < req.min_years_experience:
        concerns.append(
            f"{years:.1f} years experience vs. {req.min_years_experience:.0f}+ typically expected"
        )
    else:
        evidence.append(f"{years:.1f} years of relevant experience")

    # domain relevance: does work history text mention the role's domain keywords?
    history_text = " ".join(
        f"{w.title} {w.description}" for w in cand.work_history
    ).lower()
    domain_hits = sum(1 for kw in req.domain_keywords if kw in history_text)
    domain_score = (domain_hits / len(req.domain_keywords)) if req.domain_keywords else 0.5
    if domain_hits:
        evidence.append(f"Domain experience in: {', '.join(k for k in req.domain_keywords if k in history_text)}")

    combined = 0.6 * years_score + 0.4 * domain_score
    return combined, evidence, concerns


def score_trajectory(cand: CandidateProfile) -> (float, List[str], List[str]):
    evidence, concerns = [], []
    if not cand.work_history:
        return 0.3, evidence, ["No work history on file"]

    promotions = sum(1 for w in cand.work_history if w.is_promotion_from_prev)
    if promotions:
        evidence.append(f"{promotions} internal promotion(s) — track record of growth")

    avg_tenure = cand.avg_tenure_years
    if avg_tenure < 1.0 and cand.num_jobs >= 3:
        concerns.append(f"Short average tenure (~{avg_tenure:.1f} yrs/role across {cand.num_jobs} roles)")
        tenure_score = 0.3
    elif avg_tenure < 1.5:
        tenure_score = 0.6
    else:
        tenure_score = 1.0
        evidence.append(f"Stable tenure (~{avg_tenure:.1f} yrs/role)")

    promotion_score = min(1.0, 0.5 + 0.25 * promotions)
    return 0.5 * tenure_score + 0.5 * promotion_score, evidence, concerns


def score_behavioral_signals(req: RoleRequirements, cand: CandidateProfile) -> (float, List[str], List[str]):
    evidence, concerns = [], []
    p = cand.platform
    score = 0.0
    components = 0

    if p.github_repos or p.github_stars:
        components += 1
        relevant_lang = any(
            _fuzzy_skill_match(lang, req.must_have_skills + req.nice_to_have_skills) > 0.75
            for lang in p.github_top_languages
        )
        gh_score = min(1.0, (p.github_stars / 200) + (p.github_repos / 30))
        if relevant_lang:
            gh_score = min(1.0, gh_score + 0.2)
            evidence.append(f"Active GitHub in relevant stack ({', '.join(p.github_top_languages)}), {p.github_stars} stars")
        score += gh_score

    if p.github_recent_activity:
        components += 1
        score += 1.0
        evidence.append("Recently active on GitHub (last 6 months)")

    if p.certifications:
        components += 1
        score += min(1.0, len(p.certifications) / 3)
        evidence.append(f"Certifications: {', '.join(p.certifications)}")

    if p.stackoverflow_reputation > 1000:
        components += 1
        score += min(1.0, p.stackoverflow_reputation / 10000)
        evidence.append(f"StackOverflow reputation: {p.stackoverflow_reputation}")

    if p.publications_or_talks:
        components += 1
        score += min(1.0, p.publications_or_talks / 3)
        evidence.append(f"{p.publications_or_talks} publication(s)/talk(s) — visible thought leadership")

    if components == 0:
        return 0.3, evidence, ["No platform activity signals found"]  # neutral-low, not punitive

    return min(1.0, score / components), evidence, concerns


def score_semantic_fit(req: RoleRequirements, cand: CandidateProfile, corpus_cache: Dict) -> float:
    """TF-IDF cosine similarity as a lightweight, dependency-free stand-in
    for embedding similarity. In production, swap this for real embeddings
    (e.g. voyage-3 / text-embedding-3) computed once and cached — the rest
    of the pipeline is agnostic to which similarity function is used."""
    jd_text = " ".join([
        req.role_summary, " ".join(req.must_have_skills),
        " ".join(req.nice_to_have_skills), " ".join(req.domain_keywords),
        " ".join(req.behavioral_traits),
    ])
    cand_text = " ".join([
        cand.headline, cand.raw_summary, " ".join(cand.skills),
        " ".join(f"{w.title} {w.description}" for w in cand.work_history),
    ])

    key = "semantic_matrix"
    if key not in corpus_cache:
        vectorizer = TfidfVectorizer(stop_words="english")
        corpus_cache[key] = vectorizer
    else:
        vectorizer = corpus_cache[key]

    # fit fresh each call on just these two docs — simple & robust for demo scale
    tfidf = TfidfVectorizer(stop_words="english")
    try:
        matrix = tfidf.fit_transform([jd_text, cand_text])
        sim = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
        return float(sim)
    except ValueError:
        return 0.0


def score_risk_penalty(req: RoleRequirements, cand: CandidateProfile) -> (float, List[str]):
    concerns = []
    penalty = 0.0

    seniority_rank = {"junior": 1, "mid": 2, "senior": 3, "staff": 4, "lead": 4, "director": 5}
    req_rank = seniority_rank.get(req.seniority_level, 2)
    cand_title_l = cand.current_title.lower()
    cand_rank = next((v for k, v in seniority_rank.items() if k in cand_title_l), req_rank)
    if req_rank - cand_rank >= 2:
        penalty += 0.2
        concerns.append(f"Seniority gap: role needs '{req.seniority_level}', candidate reads as more junior")
    if cand_rank - req_rank >= 2:
        penalty += 0.05  # overqualified is a minor, not severe, risk
        concerns.append("Candidate may be overqualified — flight-risk / comp mismatch possible")

    for red_flag in req.red_flags_to_penalize:
        if red_flag.lower() in (cand.raw_summary + " " + cand.headline).lower():
            penalty += 0.15
            concerns.append(f"Matched red flag pattern: {red_flag}")

    return min(0.5, penalty), concerns


def score_candidate(req: RoleRequirements, cand: CandidateProfile,
                     weights: Dict[str, float] = None, corpus_cache: Dict = None) -> ScoreBreakdown:
    weights = weights or DEFAULT_WEIGHTS
    corpus_cache = corpus_cache if corpus_cache is not None else {}

    semantic = score_semantic_fit(req, cand, corpus_cache)
    skill_cov, sk_ev, sk_con = score_skill_coverage(req, cand)
    exp_rel, exp_ev, exp_con = score_experience_relevance(req, cand)
    traj, traj_ev, traj_con = score_trajectory(cand)
    behavior, beh_ev, beh_con = score_behavioral_signals(req, cand)
    risk, risk_con = score_risk_penalty(req, cand)

    composite = (
        weights["semantic_fit"] * semantic +
        weights["skill_coverage"] * skill_cov +
        weights["experience_relevance"] * exp_rel +
        weights["trajectory"] * traj +
        weights["behavioral_signals"] * behavior
    ) - risk
    composite = max(0.0, min(1.0, composite))

    evidence = sk_ev + exp_ev + traj_ev + beh_ev
    concerns = sk_con + exp_con + traj_con + beh_con + risk_con

    return ScoreBreakdown(
        semantic_fit=round(semantic, 3),
        skill_coverage=round(skill_cov, 3),
        experience_relevance=round(exp_rel, 3),
        trajectory=round(traj, 3),
        behavioral_signals=round(behavior, 3),
        risk_penalty=round(risk, 3),
        composite=round(composite, 3),
        evidence=evidence,
        concerns=concerns,
    )
