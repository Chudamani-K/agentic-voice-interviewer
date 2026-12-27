"""Resume upload and processing (resume-based interview mode).

POST /resumes: PDF + optional job description -> structured profile, supported topics with
gap analysis, and a suggested difficulty. The profile is stored (not the raw resume); the
returned resume_id is then used to start a resume-mode interview.
"""

import uuid

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.database import repository
from backend.schemas import ResumeUploadResponse
from backend.services.llm_service import AllProvidersFailedError
from backend.services.resume_parser import MAX_FILE_BYTES, ResumeParsingError
from backend.tools import resume_tools

router = APIRouter(prefix="/resumes", tags=["resumes"])

MAX_JOB_DESCRIPTION_CHARS = 6000


@router.post("", response_model=ResumeUploadResponse)
def upload_resume(
    file: UploadFile = File(...),
    candidate_id: str = Form(...),
    job_description: str = Form(""),
) -> ResumeUploadResponse:
    try:
        text = resume_tools.extract_resume_text(file.file.read(MAX_FILE_BYTES + 1))
    except ResumeParsingError as error:
        raise HTTPException(400, str(error)) from error

    job_description = job_description.strip()[:MAX_JOB_DESCRIPTION_CHARS]
    try:
        profile = resume_tools.extract_candidate_profile(text, job_description).model_dump()
    except AllProvidersFailedError as error:
        raise HTTPException(503, "All AI providers are currently unavailable. Please try again in a minute.") from error

    topics = resume_tools.find_interview_topics(profile, job_description)
    resume_id = str(uuid.uuid4())
    repository.save_resume(resume_id, candidate_id, profile, job_description, topics)
    return ResumeUploadResponse(
        resume_id=resume_id,
        candidate_id=candidate_id,
        profile=profile,
        topics=topics,
        suggested_difficulty=resume_tools.suggest_difficulty(profile["years_of_experience"]),
    )
