"""Reason faithfulness: does each one-line match reason only say things supported by the job text and what the person said?

1. Judge:      python -m evals.faithfulness --judge 100
   An LLM judge checks the top-1 reason for each persona from evals/results/persona_eval_rows.json.
2. Calibrate:  the judge is itself an LLM, so its verdicts need checking. `--judge` also writes
   evals/results/faithfulness_labels_todo.csv (50 rows, judge verdict hidden). Fill the `human_supported` column with y/n.
3. Agreement:  python -m evals.faithfulness --agreement
   Reports raw agreement and Cohen's kappa between your labels and the judge.
"""
import argparse
import asyncio
import csv
import json
import random
from pathlib import Path

from pydantic import BaseModel, Field

from app.config import settings
from app.jobs import matcher
from app.services.llm_service import generate_structured_response
from evals.common import Pacer, bootstrap_ci

RESULTS = Path(__file__).parent / "results"
TODO = RESULTS / "faithfulness_labels_todo.csv"
VERDICTS = RESULTS / "faithfulness_judge.json"

JUDGE_PROMPT = """You check a job-matching assistant's explanation for unsupported claims.
A claim is SUPPORTED only if it is stated in the JOB TEXT or in what the PERSON SAID. Reasonable paraphrase is fine;
new facts (skills, perks, seniority, location, team details) that appear in neither are UNSUPPORTED.

PERSON SAID: {message}

JOB TEXT: {job}

EXPLANATION: {reason}
"""


class Verdict(BaseModel):
    supported: bool = Field(description="True if every claim in the explanation is supported")
    unsupported_claim: str = Field(default="", description="The first unsupported claim, if any")


async def judge(n: int):
    settings.jobs_source = "live"
    jobs = matcher.load_jobs()
    rows = json.loads((RESULTS / "persona_eval_rows.json").read_text())
    personas = {p["target"]: p for p in json.loads((RESULTS / "personas.json").read_text())}
    items = []
    for r in rows:
        if r["top5_D"] and r["reasons_D"].get(r["top5_D"][0]):
            jid = r["top5_D"][0]
            items.append({"persona_target": r["target"], "job_id": jid, "message": personas[r["target"]]["message"],
                          "job": matcher._job_text(jobs[jid])[:1400], "reason": r["reasons_D"][jid]})
    items = items[:n]
    pacer = Pacer(6000)
    out = json.loads(VERDICTS.read_text()) if VERDICTS.exists() else []   # resume after interruptions
    done = {o["persona_target"] for o in out}
    for k, it in enumerate(items, 1):
        if it["persona_target"] in done:
            continue
        try:
            v, _, _ = await pacer.call(900, generate_structured_response,
                                       JUDGE_PROMPT.format(message=it["message"], job=it["job"], reason=it["reason"]), Verdict)
        except Exception as e:
            print(f"  skipped {k}/{len(items)} after retries: {e}"); continue
        out.append({**it, "judge_supported": v.supported, "unsupported_claim": v.unsupported_claim})
        VERDICTS.write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print(f"  judged {k}/{len(items)}: {'OK' if v.supported else 'UNSUPPORTED: ' + v.unsupported_claim[:80]}")
    rate = [float(o["judge_supported"]) for o in out]
    summary = {"reasons_judged": len(out), "supported_rate": round(sum(rate) / len(rate), 3),
               "supported_rate_95ci": [round(x, 3) for x in bootstrap_ci(rate)], "judge_model": settings.groq_model_name,
               "judge_calibrated": False}
    (RESULTS / "faithfulness_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    sample = random.Random(3).sample(range(len(out)), min(50, len(out)))
    with open(TODO, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "person_said", "job_text", "explanation", "human_supported (y/n)"])
        for i in sample:
            w.writerow([i, out[i]["message"], out[i]["job"], out[i]["reason"], ""])
    print(f"Label sheet for calibration: {TODO}")


def agreement():
    verdicts = json.loads(VERDICTS.read_text())
    pairs = []
    with open(TODO, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            h = row["human_supported (y/n)"].strip().lower()
            if h in ("y", "n"):
                pairs.append((h == "y", verdicts[int(row["row"])]["judge_supported"]))
    if not pairs:
        print("No labels yet: fill the human_supported column in", TODO); return
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ph, pj = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = ph * pj + (1 - ph) * (1 - pj)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    res = {"labelled": n, "agreement": round(po, 3), "cohens_kappa": round(kappa, 3), "human_supported_rate": round(ph, 3)}
    s = json.loads((RESULTS / "faithfulness_summary.json").read_text())
    s.update({"judge_calibrated": True, "calibration": res})
    (RESULTS / "faithfulness_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", type=int, default=0)
    ap.add_argument("--agreement", action="store_true")
    a = ap.parse_args()
    asyncio.run(judge(a.judge)) if a.judge else agreement()
