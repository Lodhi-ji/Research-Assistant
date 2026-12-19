"""Synthetic-persona eval over the live (real) postings.

For each sampled posting, an LLM writes a first-person message from a job seeker who would want that job
(paraphrased: no company name, no exact title) plus one thing they'd never take. The source posting is the hidden
target. We then compare four matcher variants on the same personas:

  A  BM25 on the raw message                       (keyword baseline)
  B  embeddings on the raw message                 (semantic baseline)
  C  LLM profile extraction -> embeddings -> never-take filter
  D  C + LLM rerank with reasons                   (the production pipeline)

Metrics: recall@5 (target in top 5), MRR@10, never-take violation@5, LLM tokens per match.
These personas are SYNTHETIC: LLM-written text is cleaner than real people, so treat scores as an upper bound.

Run:  python -m evals.persona_eval --n 100
"""
import argparse
import asyncio
import json
import random
import re
import time
from pathlib import Path

from pydantic import BaseModel, Field

from app.config import settings
from app.jobs import matcher
from app.jobs.schemas import UserProfile
from app.services.llm_service import generate_structured_response
from evals.common import BM25, Pacer, bootstrap_ci, recall_at, reciprocal_rank, tokenize

RESULTS = Path(__file__).parent / "results"
PERSONAS = RESULTS / "personas.json"
NEVER_PHRASES = {"crypto": "crypto or blockchain companies", "defense": "defense or military work",
                 "people-management": "managing a team of people", "gambling": "gambling or betting companies",
                 "on-call": "on-call rotations"}

GEN_PROMPT = """Write what a job seeker would type to a job-matching assistant, in first person, 2-4 sentences.
They would genuinely want the job below. Describe their skills and the kind of work they want next IN YOUR OWN WORDS.
Do NOT mention the company name or copy the job title; paraphrase. Sound like a real person, not a job ad.
End with one sentence saying they would never take {never}.

Job: {title}
{description}
"""


class Persona(BaseModel):
    message: str = Field(description="The job seeker's message")


async def generate_personas(n: int, jobs: dict, pacer: Pacer, seed: int = 7) -> list:
    if PERSONAS.exists():
        cached = json.loads(PERSONAS.read_text())
        if len(cached) >= n:
            return cached[:n]
        raise SystemExit(f"Only {len(cached)} cached personas; rerun with --n {len(cached)} or delete {PERSONAS} to regenerate.")
    rng = random.Random(seed)
    present = sorted({t for j in jobs.values() for t in j["tags"]})
    pool = [jid for jid, j in jobs.items() if len(j["description"]) > 300]
    targets = rng.sample(pool, n)
    out = []
    for i, jid in enumerate(targets, 1):
        j = jobs[jid]
        never = rng.choice([t for t in present if t not in j["tags"]])
        prompt = GEN_PROMPT.format(never=NEVER_PHRASES[never], title=j["title"], description=j["description"][:900])
        p, _, _ = await pacer.call(700, generate_structured_response, prompt, Persona)
        out.append({"target": jid, "target_title": j["title"], "never_tag": never, "message": p.message})
        print(f"  persona {i}/{n}")
        PERSONAS.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def title_leak(message: str, title: str) -> float:
    """Share of the job title's words that appear in the persona message (lexical leakage check)."""
    t = set(tokenize(title))
    return len(t & set(tokenize(message))) / len(t) if t else 0.0


async def main(n: int):
    settings.jobs_source = "live"
    jobs = matcher.load_jobs()
    ids = list(jobs)
    pacer = Pacer(6000)
    personas = await generate_personas(n, jobs, pacer)
    bm25 = BM25([matcher._job_text(jobs[j]) for j in ids])
    matcher.get_jobs_collection()

    rows_path = RESULTS / "persona_eval_rows.json"
    rows = json.loads(rows_path.read_text()) if rows_path.exists() else []   # resume after quota interruptions
    done = {r["target"] for r in rows}
    for i, p in enumerate(personas, 1):
        if p["target"] in done:
            continue
        msg, tgt, bad = p["message"], p["target"], p["never_tag"]
        s = bm25.scores(msg)
        A = [ids[k] for k in s.argsort()[::-1][:10]]
        B = matcher.retrieve_jobs(msg, 10)

        prof, tin1, tout1 = await pacer.call(900, matcher.extract_profile, msg, UserProfile(), matcher.tag_vocabulary(jobs))
        C_raw = matcher.retrieve_jobs(" ".join(prof.wants + prof.skills) or msg, 16)
        C, _ = matcher.apply_exclusions(C_raw, prof.excluded_tags, jobs)
        C = C[:10]
        try:
            ranked, tin2, tout2 = await pacer.call(1600, matcher.rerank, prof, C[:matcher.RERANK_N], jobs)
            top = [r.job_id for r in ranked]
            reasons = {r.job_id: r.reason for r in ranked}
        except Exception as e:
            print(f"  rerank failed: {e}"); top, reasons, tin2, tout2 = [], {}, 0, 0
        D = top + [j for j in C if j not in top]

        def viol(r): return float(any(bad in jobs[j]["tags"] for j in r[:5]))
        row = {"target": tgt, "never_tag": bad, "extracted_tags": prof.excluded_tags, "leak": title_leak(msg, p["target_title"]),
               "tokens": tin1 + tout1 + tin2 + tout2, "top5_D": D[:5], "reasons_D": reasons}
        for name, r in (("A", A), ("B", B), ("C", C), ("D", D)):
            row[name] = {"recall5": recall_at(r, tgt, 5), "rr": reciprocal_rank(r, tgt, 10), "viol5": viol(r)}
        rows.append(row)
        rows_path.write_text(json.dumps(rows, indent=1))
        print(f"[{i}/{len(personas)}] hit@5 A={row['A']['recall5']:.0f} B={row['B']['recall5']:.0f} "
              f"C={row['C']['recall5']:.0f} D={row['D']['recall5']:.0f}  viol A={row['A']['viol5']:.0f} D={row['D']['viol5']:.0f}")

    summary = {"n": len(rows), "corpus_size": len(jobs), "snapshot": time.strftime("%Y-%m-%d"),
               "persona_writer_model": "qwen/qwen3.8-27b", "pipeline_model": settings.groq_model_name,
               "mean_title_leak": round(sum(r["leak"] for r in rows) / len(rows), 3),
               "never_tag_extracted_rate": round(sum(r["never_tag"] in r["extracted_tags"] for r in rows) / len(rows), 3),
               "mean_tokens_per_match_D": round(sum(r["tokens"] for r in rows) / len(rows))}
    for v in "ABCD":
        rec = [r[v]["recall5"] for r in rows]
        summary[v] = {"recall@5": round(sum(rec) / len(rec), 3), "recall@5_95ci": [round(x, 3) for x in bootstrap_ci(rec)],
                      "mrr@10": round(sum(r[v]["rr"] for r in rows) / len(rows), 3),
                      "violation@5": round(sum(r[v]["viol5"] for r in rows) / len(rows), 3)}
    (RESULTS / "persona_eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    asyncio.run(main(ap.parse_args().n))
