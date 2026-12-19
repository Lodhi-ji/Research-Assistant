"""Company-side eval: shortlist candidates for a role, scored against a public labelled dataset.

Dataset: cnamuangtoun/resume-job-description-fit on Hugging Face (test split): resume/job-description pairs labelled
Good Fit / Potential Fit / No Fit. The dataset has no card, so how the labels were produced is undocumented; it is
not redistributed here (downloaded to data/ at run time, which is git-ignored).

For every job description with at least one Good Fit and one No Fit resume, each variant ranks that JD's resumes:
  bm25          keyword baseline
  emb_plain     MiniLM on the raw text (the model silently truncates at 256 tokens, i.e. ~the first page)
  emb_chunked   MiniLM over ~1000-char chunks, averaged (reads the whole resume)
  hybrid        reciprocal-rank fusion of bm25 + emb_chunked
  llm_rerank    (--llm) LLM scores emb_chunked's top 8 for a subset of JDs
Metrics: NDCG@5 with gains Good=2 / Potential=1 / No=0, and AUC (Good vs No) per JD, with 95% bootstrap CIs.

Run:  python -m evals.shortlist_eval            (retrieval variants, no LLM)
      python -m evals.shortlist_eval --llm 20   (adds LLM rerank on 20 JDs)
"""
import argparse
import asyncio
import csv
import json
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np
from pydantic import BaseModel, Field
from typing import List

from app.services.llm_service import generate_structured_response
from evals.common import BM25, Pacer, auc, bootstrap_ci, embed, ndcg_at

URL = "https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit/resolve/main/test.csv"
LOCAL = Path("data") / "resume_fit_test.csv"
RESULTS = Path(__file__).parent / "results"
GAIN = {"Good Fit": 2, "Potential Fit": 1, "No Fit": 0}
RERANK_TOP = 8

LLM_PROMPT = """You are shortlisting candidates for the role below. Score each candidate 0-10 for fit, using only what is written.

Role:
{jd}

Candidates:
{cands}
"""


class CandScore(BaseModel):
    candidate: int
    score: int = Field(ge=0, le=10)


class CandScores(BaseModel):
    scores: List[CandScore]


def load():
    if not LOCAL.exists():
        LOCAL.parent.mkdir(exist_ok=True)
        LOCAL.write_bytes(httpx.get(URL, follow_redirects=True, timeout=120).content)
    csv.field_size_limit(10 ** 9)
    rows = list(csv.DictReader(open(LOCAL, encoding="utf-8")))
    groups = defaultdict(list)
    for r in rows:
        groups[r["job_description_text"]].append((r["resume_text"], GAIN[r["label"]]))
    return {jd: c for jd, c in groups.items() if any(g == 2 for _, g in c) and any(g == 0 for _, g in c) and len(c) >= 5}


def chunked_embed(texts, size=1000):
    chunks, owner = [], []
    for i, t in enumerate(texts):
        parts = [t[k:k + size] for k in range(0, max(len(t), 1), size)] or [""]
        chunks += parts; owner += [i] * len(parts)
    E = embed(chunks)
    out = np.zeros((len(texts), E.shape[1]))
    for e, i in zip(E, owner):
        out[i] += e
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def rrf(*score_lists, k=60):
    fused = np.zeros(len(score_lists[0]))
    for s in score_lists:
        ranks = np.empty(len(s)); ranks[np.argsort(-s)] = np.arange(len(s))
        fused += 1.0 / (k + ranks + 1)
    return fused


def metrics(order, gains):
    ranked = [gains[i] for i in order]
    pos = [-r for r, g in enumerate(ranked) if g == 2]   # higher = better rank
    neg = [-r for r, g in enumerate(ranked) if g == 0]
    return ndcg_at(ranked, gains, 5), auc(pos, neg)


async def llm_order(jd, resumes, base_order, pacer):
    top = base_order[:RERANK_TOP]
    cands = "\n\n".join(f"[{n}] {resumes[i][:1100]}" for n, i in enumerate(top))
    res, tin, tout = await pacer.call(3200, generate_structured_response, LLM_PROMPT.format(jd=jd[:1500], cands=cands), CandScores)
    score = {s.candidate: s.score for s in res.scores if 0 <= s.candidate < len(top)}
    reordered = sorted(range(len(top)), key=lambda n: (-score.get(n, -1), n))
    return [top[n] for n in reordered] + base_order[RERANK_TOP:], tin + tout


async def main(n_llm: int):
    groups = load()
    resumes_all = sorted({r for c in groups.values() for r, _ in c})
    idx = {r: i for i, r in enumerate(resumes_all)}
    bm25 = BM25(resumes_all)
    E_plain = embed(resumes_all)
    E_chunk = chunked_embed(resumes_all)
    jds = sorted(groups)
    J_plain, J_chunk = embed(jds), chunked_embed(jds)

    per = defaultdict(lambda: {"ndcg5": [], "auc": []})
    base_orders = {}
    for j, jd in enumerate(jds):
        cand = groups[jd]
        ii = [idx[r] for r, _ in cand]
        gains = [g for _, g in cand]
        s = {"bm25": bm25.scores(jd)[ii], "emb_plain": E_plain[ii] @ J_plain[j], "emb_chunked": E_chunk[ii] @ J_chunk[j]}
        s["hybrid"] = rrf(s["bm25"], s["emb_chunked"])
        for name, sc in s.items():
            order = list(np.argsort(-sc))
            nd, au = metrics(order, gains)
            per[name]["ndcg5"].append(nd); per[name]["auc"].append(au)
            if name == "emb_chunked":   # best retrieval variant; the LLM reranks its top 8
                base_orders[jd] = order

    summary = {"dataset": "cnamuangtoun/resume-job-description-fit (test)", "label_provenance": "undocumented (no dataset card)",
               "job_descriptions": len(jds), "pairs": sum(len(c) for c in groups.values()), "variants": {}}
    for name, m in per.items():
        summary["variants"][name] = {"ndcg@5": round(float(np.mean(m["ndcg5"])), 3),
                                     "ndcg@5_95ci": [round(x, 3) for x in bootstrap_ci(m["ndcg5"])],
                                     "auc": round(float(np.nanmean(m["auc"])), 3)}

    if n_llm:
        pacer, sub, tokens = Pacer(6000), jds[:n_llm], 0
        base_nd, llm_nd = [], []
        for k, jd in enumerate(sub, 1):
            cand = groups[jd]; resumes = [r for r, _ in cand]; gains = [g for _, g in cand]
            order, t = await llm_order(jd, resumes, base_orders[jd], pacer)
            tokens += t
            base_nd.append(metrics(base_orders[jd], gains)[0]); llm_nd.append(metrics(order, gains)[0])
            print(f"  LLM rerank {k}/{len(sub)}: emb_chunked={base_nd[-1]:.2f} llm={llm_nd[-1]:.2f}")
        diff = [b - a for a, b in zip(base_nd, llm_nd)]
        summary["llm_rerank_subset"] = {"job_descriptions": len(sub), "emb_chunked_ndcg@5": round(float(np.mean(base_nd)), 3),
                                        "llm_rerank_ndcg@5": round(float(np.mean(llm_nd)), 3),
                                        "delta_95ci": [round(x, 3) for x in bootstrap_ci(diff)],
                                        "tokens_per_role": round(tokens / len(sub))}
    (RESULTS / "shortlist_eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", type=int, default=0)
    asyncio.run(main(ap.parse_args().llm))
