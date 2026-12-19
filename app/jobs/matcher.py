import json
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from app.config import settings
from app.logger import logger
from app.rag.vector_store import get_chroma_client, get_embedding_function
from app.services.llm_service import generate_structured_response
from app.jobs.schemas import UserProfile, Ranking, JobMatch, ExcludedJob

DATA_DIR = Path(__file__).parent / "data"
RETRIEVE_K = 12     # candidates pulled by semantic search
RERANK_N = 6        # candidates the LLM sees (keeps the prompt within token limits)

_PROFILES: Dict[str, UserProfile] = {}   # session_id -> accumulated profile (conversation memory)

EXTRACT_PROMPT = """
You read what a job seeker says and record what they want. Use ONLY what they said; never invent preferences.
Allowed tag vocabulary for excluded_tags: {vocab}
Map anything they say they would never take onto those tags only (e.g. "no betting companies" -> "gambling"). If nothing maps, leave excluded_tags empty.

Already known about this person:
{known}

Their new message:
{message}
"""

RERANK_PROMPT = """
You are a thoughtful friend who knows this person well. Score each job 0-10 for fit and give ONE plain sentence of why,
tying it to something the person actually said. Do not mention anything that is not in the job text. Only use the job ids provided.

Person: wants={wants}; skills={skills}; location={location}

Jobs:
{jobs}
"""


def jobs_path() -> Path:
    return DATA_DIR / ("jobs_live.json" if settings.jobs_source == "live" else "jobs.json")


def load_jobs() -> Dict[str, dict]:
    with open(jobs_path(), "r", encoding="utf-8") as f:
        return {j["id"]: j for j in json.load(f)}


def tag_vocabulary(jobs: Optional[Dict[str, dict]] = None) -> List[str]:
    jobs = jobs or load_jobs()
    return sorted({t for j in jobs.values() for t in j["tags"]})


def _job_text(j: dict) -> str:
    return f'{j["title"]} at {j["company"]}. Skills: {", ".join(j["skills"])}. {j["description"]}'


def get_jobs_collection():
    client = get_chroma_client()
    name = f"jobs_{settings.jobs_source}"
    col = client.get_or_create_collection(name=name, embedding_function=get_embedding_function())
    jobs = load_jobs()
    if set(col.get()["ids"]) != set(jobs):   # re-index when the posting set changed (e.g. after a refresh)
        client.delete_collection(name)
        col = client.get_or_create_collection(name=name, embedding_function=get_embedding_function())
        ids = list(jobs)
        for i in range(0, len(ids), 200):
            batch = ids[i:i + 200]
            col.upsert(ids=batch, documents=[_job_text(jobs[j]) for j in batch])
        logger.info(f"Indexed {len(jobs)} job postings ({settings.jobs_source}).")
    return col


def retrieve_jobs(query: str, k: int = RETRIEVE_K) -> List[str]:
    """Semantic search; returns job ids best-first."""
    col = get_jobs_collection()
    res = col.query(query_texts=[query], n_results=min(k, col.count()))
    return res["ids"][0]


def apply_exclusions(job_ids: List[str], excluded_tags: List[str], jobs: Dict[str, dict]):
    """Hard constraint: drop any job carrying a tag the person said they'd never take."""
    kept, dropped = [], []
    banned = set(excluded_tags)
    for jid in job_ids:
        hit = banned.intersection(jobs[jid]["tags"])
        if hit:
            dropped.append(ExcludedJob(job_id=jid, title=jobs[jid]["title"], because=sorted(hit)[0]))
        else:
            kept.append(jid)
    return kept, dropped


def validate_ranking(ranking: Ranking, allowed_ids: List[str]):
    """Discard anything the LLM invented or repeated; best score first."""
    seen, out = set(), []
    for r in sorted(ranking.ranked, key=lambda r: -r.score):
        if r.job_id in allowed_ids and r.job_id not in seen:
            seen.add(r.job_id)
            out.append(r)
    return out


def _merge(old: UserProfile, new: UserProfile) -> UserProfile:
    def union(a, b): return list(dict.fromkeys([*a, *b]))
    return UserProfile(
        wants=union(old.wants, new.wants), skills=union(old.skills, new.skills),
        location_preference=new.location_preference or old.location_preference,
        never_take=union(old.never_take, new.never_take),
        excluded_tags=union(old.excluded_tags, new.excluded_tags),
    )


async def extract_profile(message: str, known: UserProfile, vocab: List[str]):
    prompt = EXTRACT_PROMPT.format(vocab=vocab, known=known.model_dump_json(), message=message)
    new, tin, tout = await generate_structured_response(prompt, UserProfile)
    new.excluded_tags = [t for t in new.excluded_tags if t in vocab]   # enforce the vocabulary
    return _merge(known, new), tin, tout


async def rerank(profile: UserProfile, shortlist: List[str], jobs: Dict[str, dict]):
    """LLM scores each shortlisted job and writes a reason; returns (validated ranking, in_tokens, out_tokens)."""
    listing = "\n".join(
        f'{jid} | {jobs[jid]["title"]} @ {jobs[jid]["company"]} | {jobs[jid]["location"]} | '
        f'{", ".join(jobs[jid]["skills"])} | {jobs[jid]["description"][:200]}' for jid in shortlist)
    prompt = RERANK_PROMPT.format(wants=profile.wants, skills=profile.skills,
                                  location=profile.location_preference, jobs=listing)
    ranking, tin, tout = await generate_structured_response(prompt, Ranking)
    return validate_ranking(ranking, shortlist), tin, tout


async def match_jobs(message: str, session_id: Optional[str] = None, top_k: int = 5) -> dict:
    start = time.time()
    session_id = session_id or str(uuid.uuid4())
    jobs = load_jobs()
    meta = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "fallback": False}
    stub = settings.llm_provider.lower() == "stub"   # load testing: measure our own backend without LLM calls

    if stub:
        profile = UserProfile(wants=[message])
    else:
        profile, tin, tout = await extract_profile(message, _PROFILES.get(session_id, UserProfile()), tag_vocabulary(jobs))
        meta["llm_calls"] += 1; meta["input_tokens"] += tin; meta["output_tokens"] += tout
    _PROFILES[session_id] = profile

    query = " ".join(profile.wants + profile.skills) or message
    candidates = retrieve_jobs(query)
    candidates, excluded = apply_exclusions(candidates, profile.excluded_tags, jobs)
    shortlist = candidates[:RERANK_N]

    ranked = []
    if stub:
        meta["fallback"] = True
    else:
        try:
            ranked, tin, tout = await rerank(profile, shortlist, jobs)
            meta["llm_calls"] += 1; meta["input_tokens"] += tin; meta["output_tokens"] += tout
        except Exception as e:   # degrade gracefully to retrieval order
            logger.warning(f"Rerank failed, falling back to retrieval order: {e}")
            meta["fallback"] = True
    if not ranked:
        ranked_ids = shortlist
        matches = [JobMatch(job_id=j, title=jobs[j]["title"], company=jobs[j]["company"], location=jobs[j]["location"], url=jobs[j].get("url"),
                            score=0, reason="Closest semantic match to what you described.") for j in ranked_ids]
    else:
        matches = [JobMatch(job_id=r.job_id, title=jobs[r.job_id]["title"], company=jobs[r.job_id]["company"],
                            location=jobs[r.job_id]["location"], url=jobs[r.job_id].get("url"), score=r.score, reason=r.reason) for r in ranked]

    meta["latency_s"] = round(time.time() - start, 2)
    return {"session_id": session_id, "profile": profile, "matches": matches[:top_k], "excluded": excluded, "metadata": meta}
