"""Resume tools.

- extract_resume_text:        PDF -> text (services/resume_parser.py)
- extract_candidate_profile:  ONE structured LLM call: skills, languages, frameworks,
                              projects, experience, and the job description's requirements
- find_interview_topics:      deterministic mapping of the profile and job description onto the
                              supported interview topics, with a simple gap analysis
- projects_for_topic:         the candidate's projects that used a topic's technologies
- suggest_difficulty:         starting difficulty from years of experience

Only the 5 supported topics can be interviewed (they have documentation for RAG grounding);
other technologies on the resume are kept in the profile but not examined.
"""

import re

from langchain_core.messages import HumanMessage, SystemMessage

from backend.config import AVAILABLE_TOPICS
from backend.prompts.resume_prompts import PROFILE_SYSTEM_PROMPT, PROFILE_USER_PROMPT
from backend.schemas import CandidateProfile
from backend.services import llm_service
from backend.services.resume_parser import extract_resume_text  # noqa: F401  (re-exported as a resume tool)

# Words that show experience with each supported topic (matched as whole words, lowercase).
TOPIC_KEYWORDS = {
    "Python": ["python", "django", "flask", "pandas", "numpy", "asyncio", "pytest", "pydantic"],
    "Machine Learning": ["machine learning", "scikit-learn", "sklearn", "xgboost", "pytorch", "tensorflow", "keras",
                         "classification", "regression", "model training", "deep learning", "hugging face",
                         "transformers", "nlp", "computer vision"],
    "RAG": ["rag", "retrieval-augmented", "retrieval augmented", "vector database", "vector store", "embeddings",
            "semantic search", "chromadb", "chroma", "pinecone", "faiss", "weaviate", "llamaindex", "reranking"],
    "LangChain and LangGraph": ["langchain", "langgraph", "llm agents", "ai agents", "agentic", "multi-agent"],
    "FastAPI": ["fastapi", "rest api", "rest apis", "restful", "uvicorn", "api development", "microservices"],
}

TOPICS_PER_DURATION = {15: 3, 30: 4}
IMPORTANCE_ORDER = {"critical": 4, "high": 3, "medium": 2, "low": 1}


def extract_candidate_profile(resume_text: str, job_description: str = "") -> CandidateProfile:
    messages = [
        SystemMessage(content=PROFILE_SYSTEM_PROMPT),
        HumanMessage(content=PROFILE_USER_PROMPT.format(
            resume=resume_text.replace("</resume>", ""),
            job_description=(job_description or "(none provided)").replace("</job_description>", ""),
        )),
    ]
    return llm_service.generate_structured(messages, CandidateProfile, agent_name="profile_extraction")


def _count_mentions(text: str, keywords: list[str]) -> int:
    return sum(len(re.findall(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", text)) for word in keywords)


def _profile_text(profile: dict) -> str:
    parts = profile["skills"] + profile["programming_languages"] + profile["frameworks_and_tools"]
    for project in profile["projects"]:
        parts += [project["name"], project["summary"]] + project["technologies"]
    parts.append(profile["experience_summary"])
    return " \n ".join(parts).lower()


def find_interview_topics(profile: dict, job_description: str = "") -> list[dict]:
    """Supported topics that the resume or job description involve, most important first.

    Gap analysis (deterministic):
      required by the job, barely on the resume (<= 1 mention)  -> critical (verify the gap)
      required by the job and on the resume                     -> high (verify the claim)
      on the resume, used in projects                           -> medium
      only mentioned on the resume                              -> low
    """
    resume_text = _profile_text(profile)
    job_text = " \n ".join([job_description] + profile["job_required_skills"] + profile["job_nice_to_have_skills"]).lower()
    topics = []
    for topic in AVAILABLE_TOPICS:
        keywords = TOPIC_KEYWORDS[topic]
        mentions = _count_mentions(resume_text, keywords)
        job_mentions = _count_mentions(job_text, keywords)
        required = job_mentions > 0
        if not mentions and not required:
            continue
        projects = [project["name"] for project in projects_for_topic(profile, topic)]
        if required and mentions <= 1:
            importance, reason = "critical", "required by the job but barely shown on the resume"
        elif required:
            importance, reason = "high", "required by the job and claimed on the resume"
        elif projects:
            importance, reason = "medium", "used in the candidate's projects"
        else:
            importance, reason = "low", "mentioned on the resume"
        topics.append({"topic": topic, "importance": importance, "reason": reason, "resume_mentions": mentions,
                       "job_mentions": job_mentions, "required_by_job": required, "projects": projects})
    # Most important first; among equals, what the job emphasises most, then what the resume claims most.
    topics.sort(key=lambda item: (IMPORTANCE_ORDER[item["importance"]], item["job_mentions"], item["resume_mentions"]),
                reverse=True)
    return topics


def select_topics(topic_evidence: list[dict], duration_minutes: int) -> list[str]:
    """The most important topics that fit in the interview length."""
    return [item["topic"] for item in topic_evidence[: TOPICS_PER_DURATION[duration_minutes]]]


def projects_for_topic(profile: dict, topic: str) -> list[dict]:
    keywords = TOPIC_KEYWORDS[topic]
    return [
        project for project in profile.get("projects", [])
        if _count_mentions(" ".join([project["summary"]] + project["technologies"]).lower(), keywords) > 0
    ]


def suggest_difficulty(years_of_experience: float) -> str:
    if years_of_experience < 1:
        return "easy"
    if years_of_experience < 4:
        return "medium"
    return "hard"
