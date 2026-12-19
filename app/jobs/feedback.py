"""Append-only log of real user thumbs up/down on matches; doubles as a real-user eval set."""
import json
import time
from pathlib import Path

PATH = Path("data") / "feedback.jsonl"


def log_feedback(session_id, job_id, helpful, rank=None, message=None):
    PATH.parent.mkdir(exist_ok=True)
    row = {"ts": int(time.time()), "session_id": session_id, "job_id": job_id, "helpful": helpful, "rank": rank, "message": message}
    with open(PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def summarize() -> dict:
    """Precision of what we showed, from real ratings: share of rated matches marked helpful, overall and by rank."""
    if not PATH.exists():
        return {"ratings": 0, "sessions": 0, "helpful_rate": None, "by_rank": {}}
    rows = [json.loads(l) for l in PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_rank = {}
    for r in rows:
        if r.get("rank") is not None:
            by_rank.setdefault(r["rank"], []).append(r["helpful"])
    return {
        "ratings": len(rows),
        "sessions": len({r["session_id"] for r in rows}),
        "helpful_rate": round(sum(r["helpful"] for r in rows) / len(rows), 3),
        "by_rank": {k: {"n": len(v), "helpful_rate": round(sum(v) / len(v), 3)} for k, v in sorted(by_rank.items())},
    }
