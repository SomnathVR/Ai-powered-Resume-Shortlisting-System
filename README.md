# AI Candidate Ranking System

Ranks candidates against a job description the way a strong recruiter would:
by understanding the role and the person, not by matching keywords.

## Why keyword matching fails

A keyword ATS scores "5 years Python + AWS + distributed systems" as a hard
filter. It can't tell that a candidate who wrote "rebuilt our core ledger
service to handle 10x transaction volume" has distributed-systems experience
even if they never typed the phrase "distributed systems." It also can't
tell the difference between someone who *has* to have Kubernetes and someone
for whom it's a bonus, or notice that a candidate job-hopped every 7 months
for the last 3 years. A recruiter reading the resume catches all of this
instinctively — this system tries to make that instinct explicit and
repeatable.

## Architecture — 3 stages

```
 JD text                Candidate pool (resume + platform data)
   │                              │
   ▼                              │
┌─────────────────────┐           │
│ 1. JD UNDERSTANDING │           │
│  (LLM, jd_parser.py)│           │
└─────────┬───────────┘           │
          │  RoleRequirements     │
          │  (structured)         │
          ▼                       ▼
      ┌───────────────────────────────┐
      │ 2. HYBRID SCORING (scorer.py) │   ← runs over the FULL pool, fast & cheap
      │   5 independent signals:      │
      │   semantic fit · skills ·     │
      │   experience · trajectory ·   │
      │   behavioral/platform signals │
      └───────────────┬────────────────┘
                       │ top-N by composite score
                       ▼
      ┌────────────────────────────────┐
      │ 3. LLM JUDGE (llm_judge.py)    │   ← runs ONLY on top-N
      │  reasons over full context,    │
      │  re-ranks, writes recruiter-   │
      │  ready justification per       │
      │  candidate                     │
      └───────────────┬─────────────────┘
                       ▼
              Trustworthy shortlist
        (ranked, scored, evidenced, explained)
```

**Why this split (cheap-and-broad, then expensive-and-narrow)?**
Running an LLM reasoning pass over hundreds of candidates is slow, costly,
and — because LLMs are sensitive to context length and ordering — actually
*less* reliable than a scoped comparison. So the pipeline funnels: a fast,
transparent, fully-explainable hybrid scorer narrows the whole pool down to
a strong top-N (e.g. 15), and only then does an LLM do the close-call
reasoning a recruiter would do when reading finalists carefully. This
mirrors how a real recruiting team actually works — ATS/sourcing filters
first, then a human reads the shortlist.

## Stage 1 — JD Understanding (`jd_parser.py`)

Turns free-text JD into a structured `RoleRequirements` object:
- `must_have_skills` vs `nice_to_have_skills` (an LLM can tell "5+ years
  required" from "5+ years preferred"; a keyword scan can't)
- `seniority_level`, `min_years_experience`
- `domain_keywords` (e.g. "fintech", "healthcare")
- `behavioral_traits` — the soft requirements recruiters read between the
  lines for ("thrives in ambiguity," "mentors juniors")
- `role_summary` — a plain-English one-liner used for semantic matching

Uses the Anthropic API when `ANTHROPIC_API_KEY` is set; otherwise falls
back to a transparent rule-based extractor so the whole system remains
runnable and inspectable without external dependencies.

## Stage 2 — Hybrid Scoring (`scorer.py`)

Five independent signals, each weighted and summed into one composite
score (weights are configurable per role archetype — e.g. weight skills
higher for a niche infra role, weight trajectory higher for a leadership
hire):

| Signal | What it captures | Why it's not just keyword matching |
|---|---|---|
| **Semantic fit** | Cosine similarity between the JD's full narrative and the candidate's full narrative (summary + work history) | Rewards someone whose *story* matches the role even if word choice differs |
| **Skill coverage** | Weighted must-have/nice-to-have overlap | Fuzzy + synonym matching (`node.js` ≈ `nodejs`, `ml` ≈ `machine learning`) instead of exact string match |
| **Experience relevance** | Years of experience **and** domain relevance of that experience | 8 years in an unrelated industry doesn't score the same as 8 years adjacent to the role's domain |
| **Trajectory** | Promotions, increasing scope, tenure stability vs. job-hopping | Surfaces growth signal a flat resume-keyword-count would miss |
| **Behavioral / platform signals** | GitHub activity in the relevant stack, certifications, OSS contributions, community reputation | Captures signals outside the resume text entirely |

Plus a **risk penalty** for patterns a recruiter would flag: severe
seniority mismatch, unexplained gaps, matched red-flag patterns from the JD
itself.

Every score comes with **evidence** (why the candidate scored well) and
**concerns** (why they might not) — this is what makes the shortlist
something a recruiter can actually trust and audit, rather than a black-box
number.

## Stage 3 — LLM Judge (`llm_judge.py`)

Takes the top-N from stage 2 — including their full score breakdowns,
evidence, and concerns — and asks an LLM to do a final human-style pass:
re-order for close calls the numeric score might get wrong, and write a
2–3 sentence justification per candidate a recruiter could paste directly
into a hiring-manager summary or outreach note.

## Files

```
models.py       Data classes: RoleRequirements, CandidateProfile, ScoreBreakdown, etc.
jd_parser.py    Stage 1: JD → structured requirements
scorer.py       Stage 2: hybrid multi-signal scoring
llm_judge.py    Stage 3: LLM re-ranking + justifications
sample_data.py  Synthetic JD + 8-candidate pool for demo
main.py         Orchestrates the pipeline end-to-end
```

## Running it

```bash
pip install scikit-learn numpy requests
python3 main.py --top_n 6
```

Optional — enable real LLM stages (JD understanding + final judging):
```bash
export ANTHROPIC_API_KEY=sk-...
python3 main.py --top_n 6
```
Without the key, both LLM stages fall back to transparent heuristics, so
the full pipeline (parsing → scoring → ranking → explanation) still runs
end-to-end.

Output: a console report plus `shortlist.json` with the full ranked
shortlist, per-candidate score breakdowns, evidence, concerns, and
justifications.

## Sample result

On the included sample JD (Senior Backend Engineer, fintech, Python /
distributed systems / AWS) against 8 synthetic candidates ranging from a
junior engineer to a staff-level ex-Stripe engineer to an engineering
manager who no longer codes day-to-day, the system correctly:
- Ranks the staff ex-Stripe engineer and a promoted senior engineer with
  direct payments-infra experience at the top
- Penalizes a candidate who job-hopped four times in under two years even
  though their skill list matches
- Down-ranks (but doesn't zero out) an engineering manager whose current
  role is people-management, not hands-on engineering
- Filters out a frontend-leaning full-stack developer and a junior
  engineer whose experience doesn't meet the seniority bar
- Surfaces *why* in plain English for every finalist, not just a score

## How this scales beyond the demo

- **Semantic fit**: swap the TF-IDF placeholder in `score_semantic_fit()`
  for real embeddings (e.g. Voyage AI or OpenAI embeddings), computed once
  per candidate and cached — nothing else in the pipeline needs to change.
- **Ingestion**: `CandidateProfile` is the integration boundary. Feed it
  from an ATS export, resume parser, LinkedIn/GitHub APIs, etc.
- **Weights**: `DEFAULT_WEIGHTS` in `scorer.py` can be tuned per role
  family, or learned from recruiter feedback (thumbs up/down on past
  shortlists) over time.
- **Bias auditing**: because every score is decomposed into five named
  signals with evidence/concerns, it's straightforward to audit for
  disparate impact per signal — much harder with an opaque single
  similarity score.
