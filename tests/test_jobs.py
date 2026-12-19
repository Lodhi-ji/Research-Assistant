from app.jobs.matcher import load_jobs, tag_vocabulary, apply_exclusions, validate_ranking, retrieve_jobs
from app.jobs.schemas import Ranking, RankedJob


def test_vocabulary_comes_from_postings():
    assert {"gambling", "crypto", "on-call", "defense", "people-management"} <= set(tag_vocabulary())


def test_exclusions_are_a_hard_constraint():
    jobs = load_jobs()
    kept, dropped = apply_exclusions(["J05", "J11", "J12"], ["gambling", "crypto"], jobs)
    assert kept == ["J05"]
    assert {d.job_id for d in dropped} == {"J11", "J12"}


def test_invented_or_duplicate_ids_are_discarded():
    ranking = Ranking(ranked=[RankedJob(job_id="J01", score=9, reason="a"), RankedJob(job_id="J99", score=10, reason="b"),
                              RankedJob(job_id="J01", score=3, reason="c")])
    out = validate_ranking(ranking, ["J01", "J02"])
    assert [r.job_id for r in out] == ["J01"]


def test_semantic_search_finds_relevant_role():
    assert "J03" in retrieve_jobs("semantic search ranking embeddings relevance", k=3)
