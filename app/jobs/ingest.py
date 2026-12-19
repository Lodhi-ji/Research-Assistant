"""Pull real job postings from public feeds (Remotive, Arbeitnow) into app/jobs/data/jobs_live.json.

Data credit: Remotive (remotive.com) and Arbeitnow (arbeitnow.com). Both feeds are public; we cache locally
and refresh on demand instead of hitting them per request.
Run:  python -m app.jobs.ingest
"""
import hashlib
import html
import json
import re
import time
from pathlib import Path

import httpx

OUT = Path(__file__).parent / "data" / "jobs_live.json"
UA = {"User-Agent": "research-assistant-job-matcher/0.1 (student project)"}
REMOTIVE_CATEGORIES = ["software-dev", "data", "devops", "ai-ml", "product", "design"]
ARBEITNOW_PAGES = 3

# Deterministic detectors for the "never take" vocabulary (word-boundary regexes over title + description).
TAG_RULES = {
    "gambling": r"\b(casino|betting|gambling|igaming|sportsbook|poker|wagering)\b",
    "crypto": r"\b(crypto(currenc\w*)?|blockchain|web3|defi|nft|bitcoin|ethereum)\b",
    "defense": r"\b(military|weapons?|defen[cs]e (contractor|industry|sector|systems?)|ministry of defen[cs]e|security clearance)\b",
    "on-call": r"\b(on[- ]call|pager ?duty|24/7 (support|coverage|rotation))\b",
    "people-management": r"\b(engineering manager|people management|manage (a )?team|direct reports|head of engineering|team lead)\b",
}


def clean(raw: str, limit: int = 1200) -> str:
    text = re.sub(r"<(script|style).*?</\1>", " ", raw or "", flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", html.unescape(text)).strip()
    return text[:limit]


def detect_tags(title: str, text: str) -> list:
    blob = f"{title} {text}".lower()
    return [tag for tag, rx in TAG_RULES.items() if re.search(rx, blob)]


def _list(v) -> list:
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str) and v.strip():
        return [s.strip(" '\"[]") for s in v.split(",") if s.strip(" '\"[]")]
    return []


def _norm(source, uid, title, company, location, skills, desc_html, url):
    desc = clean(desc_html)
    return {"id": f"{source}-{uid}", "title": title.strip(), "company": company.strip(), "location": (location or "Remote").strip(),
            "skills": _list(skills)[:8], "tags": detect_tags(title, desc), "description": desc, "url": url, "source": source}


def fetch_remotive(client) -> list:
    jobs = []
    for cat in REMOTIVE_CATEGORIES:
        r = client.get("https://remotive.com/api/remote-jobs", params={"category": cat}, headers=UA, timeout=30)
        r.raise_for_status()
        for j in r.json().get("jobs", []):
            jobs.append(_norm("rm", j["id"], j["title"], j["company_name"], j.get("candidate_required_location"),
                              j.get("tags"), j.get("description", ""), j["url"]))
        time.sleep(1)
    return jobs


def fetch_arbeitnow(client) -> list:
    jobs = []
    for page in range(1, ARBEITNOW_PAGES + 1):
        r = client.get("https://www.arbeitnow.com/api/job-board-api", params={"page": page}, headers=UA, timeout=30)
        r.raise_for_status()
        for j in r.json().get("data", []):
            uid = hashlib.md5(j["slug"].encode()).hexdigest()[:10]
            loc = f'{j.get("location", "")}{" (remote ok)" if j.get("remote") else ""}'
            jobs.append(_norm("an", uid, j["title"], j["company_name"], loc, j.get("tags"), j.get("description", ""), j["url"]))
        time.sleep(1)
    return jobs


def ingest() -> int:
    with httpx.Client(follow_redirects=True) as client:
        jobs = []
        for fetch in (fetch_remotive, fetch_arbeitnow):
            try:
                jobs += fetch(client)
            except Exception as e:   # one feed being down shouldn't kill the other
                print(f"{fetch.__name__} failed: {e}")
    seen, unique = set(), []
    for j in jobs:
        key = (j["title"].lower(), j["company"].lower())   # same role reposted under several URLs
        if key not in seen and len(j["description"]) > 80:
            seen.add(key); unique.append(j)
    OUT.write_text(json.dumps(unique, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(unique)} postings -> {OUT}")
    return len(unique)


if __name__ == "__main__":
    ingest()
