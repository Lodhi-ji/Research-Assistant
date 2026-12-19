"""Python stand-in for the k6 script (same endpoint, payloads and concurrency steps) for machines without k6.
Start the API with LLM_PROVIDER=stub JOBS_SOURCE=live, then:  python -m evals.load.load_test
"""
import asyncio
import json
import random
import time
from pathlib import Path

import httpx
import numpy as np

API = "http://127.0.0.1:8000/api/v1/jobs/match"
MESSAGES = ["I want to build LLM agents in Python, remote is fine", "Backend engineer, FastAPI and PostgreSQL, no on-call please",
            "Frontend React TypeScript role, product minded", "Data engineer with Spark and Airflow experience",
            "Machine learning engineer, recommender systems and ranking"]
STAGES = [5, 10, 20]
STAGE_SECONDS = 30


async def user(client, stop, lat, errs):
    while time.time() < stop:
        t = time.perf_counter()
        try:
            r = await client.post(API, json={"message": random.choice(MESSAGES), "top_k": 5}, timeout=30)
            ok = r.status_code == 200 and r.json()["matches"]
        except Exception:
            ok = False
        lat.append((time.perf_counter() - t) * 1000)
        errs.append(0 if ok else 1)


async def main():
    out = {}
    async with httpx.AsyncClient() as client:
        await client.post(API, json={"message": "warmup"}, timeout=60)
        for vus in STAGES:
            lat, errs = [], []
            stop = time.time() + STAGE_SECONDS
            await asyncio.gather(*(user(client, stop, lat, errs) for _ in range(vus)))
            out[f"{vus}_concurrent"] = {"requests": len(lat), "rps": round(len(lat) / STAGE_SECONDS, 1),
                                        "p50_ms": round(float(np.percentile(lat, 50))), "p95_ms": round(float(np.percentile(lat, 95))),
                                        "p99_ms": round(float(np.percentile(lat, 99))), "error_rate": round(sum(errs) / len(errs), 4)}
            print(vus, out[f"{vus}_concurrent"])
    Path("evals/results/load_test_summary.json").write_text(json.dumps(
        {"setup": "LLM stubbed; 862 live postings; single uvicorn worker; MacBook (local)", **out}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
