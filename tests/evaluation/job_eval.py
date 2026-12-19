"""Eval for the job-matching pipeline on hand-labelled profiles.

Compares (A) plain semantic search on the raw message against (B) the full pipeline
(profile extraction -> retrieval -> never-take filter -> LLM rerank with reasons).
Metrics: precision@3, recall@5, and never-take violation rate (forbidden job in the top 5).
"""
import asyncio
import json
import sys
import time

from app.jobs.matcher import match_jobs, retrieve_jobs

CASES = [
    {"message": "I want to build LLM agents and RAG systems in Python, remote is fine. I'd never work for gambling or crypto companies.",
     "relevant": {"J01", "J02", "J13"}, "forbidden": {"J11", "J12"}},
    {"message": "I love search, ranking and recommender systems with embeddings. No defense or military work for me.",
     "relevant": {"J03", "J04", "J02"}, "forbidden": {"J14"}},
    {"message": "Backend engineer: Python, FastAPI, PostgreSQL and Docker. I won't do on-call rotations.",
     "relevant": {"J05", "J07", "J01"}, "forbidden": {"J13", "J21"}},
    {"message": "Frontend with React and TypeScript, product-minded. I never want to manage people.",
     "relevant": {"J09", "J10"}, "forbidden": {"J24"}},
    {"message": "Data science: experimentation, A/B testing and SQL. Absolutely no crypto or gambling.",
     "relevant": {"J15", "J08"}, "forbidden": {"J11", "J12"}},
    {"message": "Infrastructure: Kubernetes, AWS, Terraform. I'm done with being on call.",
     "relevant": {"J07"}, "forbidden": {"J13", "J21"}},
]


def p_at(ranked, relevant, k):
    return sum(j in relevant for j in ranked[:k]) / k


def r_at(ranked, relevant, k):
    return sum(j in relevant for j in ranked[:k]) / len(relevant)


def v_at(ranked, forbidden, k):
    return int(any(j in forbidden for j in ranked[:k]))


async def main():
    rows = {"baseline": [], "pipeline": []}
    for i, c in enumerate(CASES, 1):
        base = retrieve_jobs(c["message"], k=5)
        out = await match_jobs(c["message"], top_k=5)
        full = [m.job_id for m in out["matches"]]
        for name, ranked in (("baseline", base), ("pipeline", full)):
            rows[name].append((p_at(ranked, c["relevant"], 3), r_at(ranked, c["relevant"], 5), v_at(ranked, c["forbidden"], 5)))
        print(f"[{i}] baseline={base}\n    pipeline={full}  excluded={[e.job_id for e in out['excluded']]}  "
              f"tags={out['profile'].excluded_tags}  {out['metadata']['latency_s']}s fallback={out['metadata']['fallback']}")
        for m in out["matches"][:2]:
            print(f"      {m.job_id} ({m.score}/10): {m.reason}")
        time.sleep(8)   # stay under the provider's tokens-per-minute limit

    n = len(CASES)
    print("\n" + "=" * 52)
    print(f"{'':10}{'P@3':>8}{'R@5':>8}{'never-take violations':>26}")
    summary = {}
    for name, r in rows.items():
        p, rc, v = (sum(x[k] for x in r) / n for k in range(3))
        summary[name] = {"precision_at_3": round(p, 3), "recall_at_5": round(rc, 3), "violation_rate": round(v, 3)}
        print(f"{name:10}{p:8.2f}{rc:8.2f}{v:26.0%}")
    json.dump(summary, open("tests/evaluation/job_eval_results.json", "w"), indent=2)


if __name__ == "__main__":
    asyncio.run(main())
