from fastapi import APIRouter, HTTPException
from app.jobs.matcher import match_jobs, load_jobs
from app.jobs.feedback import log_feedback, summarize
from app.jobs.schemas import MatchRequest, MatchResponse, FeedbackRequest
from app.services.llm_service import LLMError

router = APIRouter()


@router.post("/api/v1/jobs/match", response_model=MatchResponse)
async def match_endpoint(request: MatchRequest):
    try:
        return await match_jobs(request.message, request.session_id, request.top_k)
    except LLMError as e:
        raise HTTPException(status_code=e.status_code, detail={"error": {"code": "LLM_ERROR", "message": e.message}})


@router.post("/api/v1/jobs/feedback")
async def feedback_endpoint(request: FeedbackRequest):
    if request.job_id not in load_jobs():
        raise HTTPException(status_code=404, detail="Unknown job_id")
    log_feedback(request.session_id, request.job_id, request.helpful, request.rank, request.message)
    return {"ok": True}


@router.get("/api/v1/jobs/feedback/summary")
async def feedback_summary():
    return summarize()
