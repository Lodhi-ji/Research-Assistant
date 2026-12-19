from typing import List, Optional
from pydantic import BaseModel, Field


class UserProfile(BaseModel):
    """What a person wants, extracted from conversation."""
    wants: List[str] = Field(default_factory=list, description="Kinds of work the person wants to do next")
    skills: List[str] = Field(default_factory=list, description="Skills or tools the person mentions")
    location_preference: Optional[str] = Field(default=None, description="Stated location or remote preference, if any")
    never_take: List[str] = Field(default_factory=list, description="Things the person said they would never take, in their own words")
    excluded_tags: List[str] = Field(default_factory=list, description="never_take mapped onto ONLY tags from the allowed vocabulary")


class RankedJob(BaseModel):
    job_id: str
    score: int = Field(ge=0, le=10, description="0-10 fit for this person")
    reason: str = Field(description="One plain sentence tying the job to what the person said")


class Ranking(BaseModel):
    ranked: List[RankedJob]


class MatchRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=10)


class JobMatch(BaseModel):
    job_id: str
    title: str
    company: str
    location: str
    url: Optional[str] = None
    score: int
    reason: str


class ExcludedJob(BaseModel):
    job_id: str
    title: str
    because: str


class MatchResponse(BaseModel):
    session_id: str
    profile: UserProfile
    matches: List[JobMatch]
    excluded: List[ExcludedJob]
    metadata: dict


class FeedbackRequest(BaseModel):
    session_id: str
    job_id: str
    helpful: bool
    rank: Optional[int] = None
    message: Optional[str] = None
