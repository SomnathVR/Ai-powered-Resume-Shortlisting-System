from models import CandidateProfile, WorkHistoryItem, PlatformSignals

SAMPLE_JD = """
Senior Backend Engineer - Fintech Platform

We're looking for a Senior Backend Engineer to join our payments infrastructure
team. You'll own critical services end-to-end in a fast-paced, startup
environment. 5+ years of experience required, ideally with distributed systems
and high-throughput financial systems.

Must have: Python, distributed systems, SQL, AWS
Nice to have: Kubernetes, Go, machine learning experience is a plus

You'll mentor junior engineers and work closely with cross-functional
stakeholders including product and compliance. We value people who take
end-to-end ownership and thrive in ambiguity. This is a fintech company so
experience with financial systems or high-reliability infrastructure is a
strong plus.
"""

CANDIDATES = [
    CandidateProfile(
        candidate_id="C001",
        name="Priya Nair",
        headline="Senior Backend Engineer | Payments & Distributed Systems",
        skills=["Python", "SQL", "AWS", "Distributed Systems", "Kubernetes", "Go", "System Design"],
        work_history=[
            WorkHistoryItem("Backend Engineer", "PayFlow Inc", 2018, 2021,
                             "Built payment reconciliation services processing 2M+ transactions/day on AWS."),
            WorkHistoryItem("Senior Backend Engineer", "PayFlow Inc", 2021, None,
                             "Promoted to lead the core ledger service rewrite (Python, distributed systems). Mentors 2 junior engineers.",
                             is_promotion_from_prev=True),
        ],
        education="B.S. Computer Science",
        location="Bengaluru",
        platform=PlatformSignals(
            github_repos=14, github_stars=310, github_top_languages=["Python", "Go"],
            github_recent_activity=True, certifications=["AWS Certified Solutions Architect"],
        ),
        raw_summary="Backend engineer focused on financial infrastructure, distributed systems, and mentoring.",
    ),
    CandidateProfile(
        candidate_id="C002",
        name="Daniel Ostrowski",
        headline="Full-Stack Developer",
        skills=["JavaScript", "React", "Node.js", "MongoDB", "CSS"],
        work_history=[
            WorkHistoryItem("Junior Developer", "WebCo", 2023, 2024, "Built marketing site features."),
            WorkHistoryItem("Full-Stack Developer", "AgencyX", 2024, None, "React/Node freelance-style agency work."),
        ],
        education="Bootcamp Graduate",
        location="Remote",
        platform=PlatformSignals(github_repos=5, github_stars=8, github_top_languages=["JavaScript"]),
        raw_summary="Full-stack web developer, mostly frontend-leaning, 2 years experience.",
    ),
    CandidateProfile(
        candidate_id="C003",
        name="Wei Zhang",
        headline="Staff Software Engineer | Ex-Stripe",
        skills=["Python", "Go", "Distributed Systems", "SQL", "AWS", "Kubernetes", "gRPC"],
        work_history=[
            WorkHistoryItem("Software Engineer", "Stripe", 2015, 2018, "Payments API team, built idempotency layer."),
            WorkHistoryItem("Senior Software Engineer", "Stripe", 2018, 2021,
                             "Led high-throughput ledger service handling billions in volume.", is_promotion_from_prev=True),
            WorkHistoryItem("Staff Software Engineer", "Stripe", 2021, None,
                             "Staff engineer for core infra, mentors senior engineers, cross-team technical strategy.",
                             is_promotion_from_prev=True),
        ],
        education="M.S. Computer Science, Stanford",
        location="San Francisco",
        platform=PlatformSignals(
            github_repos=22, github_stars=890, github_top_languages=["Go", "Python"],
            github_recent_activity=True, stackoverflow_reputation=4200,
            publications_or_talks=2,
        ),
        raw_summary="Staff engineer with 9 years building financial infrastructure at scale.",
    ),
    CandidateProfile(
        candidate_id="C004",
        name="Ana Torres",
        headline="Backend Engineer | ML-curious",
        skills=["Python", "SQL", "AWS", "Machine Learning", "Airflow", "Docker"],
        work_history=[
            WorkHistoryItem("Data Engineer", "RetailCo", 2019, 2021, "ETL pipelines, Airflow, AWS."),
            WorkHistoryItem("Backend Engineer", "HealthTech Startup", 2021, 2023,
                             "Owned patient data services end-to-end in a fast-paced startup, cross-functional work with clinicians."),
            WorkHistoryItem("Backend Engineer", "HealthTech Startup", 2023, None,
                             "Continued backend + started building internal ML features for risk scoring."),
        ],
        education="B.S. Data Science",
        location="Austin",
        platform=PlatformSignals(
            github_repos=9, github_stars=45, github_top_languages=["Python"],
            certifications=["AWS Certified Developer"],
        ),
        raw_summary="Backend engineer with data engineering roots, startup experience, growing ML skillset.",
    ),
    CandidateProfile(
        candidate_id="C005",
        name="Marcus Chen",
        headline="Backend Engineer",
        skills=["Python", "SQL", "AWS", "Distributed Systems"],
        work_history=[
            WorkHistoryItem("Backend Engineer", "Startup A", 2021, 2022, "6 month contract, backend APIs."),
            WorkHistoryItem("Backend Engineer", "Startup B", 2022, 2023, "8 months, left after reorg."),
            WorkHistoryItem("Backend Engineer", "Startup C", 2023, 2024, "9 months, backend services."),
            WorkHistoryItem("Backend Engineer", "Startup D", 2024, None, "Current role, 7 months so far."),
        ],
        education="B.S. Computer Science",
        location="Remote",
        platform=PlatformSignals(github_repos=3, github_stars=2),
        raw_summary="Backend engineer with Python/AWS experience across several early-stage startups.",
    ),
    CandidateProfile(
        candidate_id="C006",
        name="Fatima Al-Sayed",
        headline="Senior Backend Engineer | Financial Services",
        skills=["Python", "Java", "SQL", "AWS", "Kubernetes", "System Design", "Kafka"],
        work_history=[
            WorkHistoryItem("Software Engineer", "BigBank Corp", 2017, 2020, "Core banking systems, Java/SQL."),
            WorkHistoryItem("Senior Software Engineer", "BigBank Corp", 2020, 2023,
                             "Led migration of legacy ledger to Python microservices on AWS/Kubernetes, high-reliability requirements.",
                             is_promotion_from_prev=True),
            WorkHistoryItem("Senior Backend Engineer", "Fintech Startup", 2023, None,
                             "Owns payments infrastructure end-to-end, mentors 3 engineers, works with compliance team directly."),
        ],
        education="B.S. Computer Engineering",
        location="New York",
        platform=PlatformSignals(
            github_repos=11, github_stars=120, github_top_languages=["Python", "Java"],
            github_recent_activity=True, certifications=["AWS Certified Solutions Architect", "CKA"],
        ),
        raw_summary="Senior backend engineer, deep financial services background, high-reliability systems, mentors engineers, compliance-savvy.",
    ),
    CandidateProfile(
        candidate_id="C007",
        name="Tom Baker",
        headline="Engineering Manager",
        skills=["Python", "Leadership", "Roadmapping", "SQL", "AWS"],
        work_history=[
            WorkHistoryItem("Senior Backend Engineer", "SaaS Co", 2016, 2020, "Backend Python services."),
            WorkHistoryItem("Engineering Manager", "SaaS Co", 2020, None,
                             "Manages a team of 8, mostly roadmap/people management, limited hands-on coding now.",
                             is_promotion_from_prev=True),
        ],
        education="B.S. Computer Science",
        location="Chicago",
        platform=PlatformSignals(github_repos=6, github_stars=15),
        raw_summary="Engineering manager, 8 years total, moved from IC to management 4 years ago.",
    ),
    CandidateProfile(
        candidate_id="C008",
        name="Ravi Kumar",
        headline="Junior Backend Engineer",
        skills=["Python", "SQL", "Flask"],
        work_history=[
            WorkHistoryItem("Backend Intern", "SmallCo", 2023, 2023, "Internship, built internal tools."),
            WorkHistoryItem("Junior Backend Engineer", "SmallCo", 2023, None, "Building CRUD APIs in Flask."),
        ],
        education="B.Tech Computer Science",
        location="Hyderabad",
        platform=PlatformSignals(github_repos=8, github_stars=20, github_recent_activity=True),
        raw_summary="Early-career backend engineer, eager to grow, 1.5 years experience.",
    ),
]
