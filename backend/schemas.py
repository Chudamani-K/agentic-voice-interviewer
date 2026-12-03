"""All Pydantic schemas in one place.

Two kinds of models live here:

1. LLM output schemas (InterviewPlan, GeneratedQuestion, Evaluation, ReportNarrative).
   These are sent to Gemini, Groq and Cohere as JSON schemas, so they follow rules
   that all three providers accept:
     - every field is required (no defaults),
     - no numeric/length constraints (Cohere rejects them, Gemini ignores some),
     - extra fields are forbidden (Groq strict mode needs additionalProperties=false).
   Value checks such as "score between 0 and 10" are done by Pydantic validators
   AFTER the response arrives, so they work the same for every provider.

2. API and internal models (requests, responses, manager decision, final report).
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

Importance = Literal["critical", "high", "medium", "low"]
Difficulty = Literal["easy", "medium", "hard"]
QuestionType = Literal[
    "conceptual",
    "definition",
    "comparison",
    "implementation",
    "coding_reasoning",
    "scenario",
    "troubleshooting",
    "design",
]
ManagerAction = Literal["follow_up", "next_question", "next_topic", "finish"]


class LLMOutput(BaseModel):
    """Base class for every schema an LLM must fill in."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Resume profile extraction (resume mode)
# ---------------------------------------------------------------------------
class ResumeProject(LLMOutput):
    name: str
    summary: str  # one or two sentences: what it does and the candidate's role
    technologies: list[str]


class CandidateProfile(LLMOutput):
    skills: list[str]
    programming_languages: list[str]
    frameworks_and_tools: list[str]
    projects: list[ResumeProject]
    years_of_experience: float  # 0 if unclear
    experience_summary: str
    # From the optional job description (empty lists when none was given)
    job_required_skills: list[str]
    job_nice_to_have_skills: list[str]


# ---------------------------------------------------------------------------
# Planner agent
# ---------------------------------------------------------------------------
class PlannedTopic(LLMOutput):
    name: str
    importance: Importance
    target_concepts: list[str]
    rationale: str


class InterviewPlan(LLMOutput):
    topics: list[PlannedTopic]
    strategy: str


# ---------------------------------------------------------------------------
# Question generator agent
# ---------------------------------------------------------------------------
class GeneratedQuestion(LLMOutput):
    question: str
    question_type: QuestionType
    concept: str
    expected_key_points: list[str]


# ---------------------------------------------------------------------------
# Answer evaluator agent
# ---------------------------------------------------------------------------
class DimensionScore(LLMOutput):
    score: int
    reason: str

    @field_validator("score")
    @classmethod
    def clamp_score(cls, value: int) -> int:
        # Providers cannot all enforce min/max in the schema, so we enforce it here.
        return max(0, min(10, value))


class Evaluation(LLMOutput):
    correctness: DimensionScore
    relevance: DimensionScore
    technical_depth: DimensionScore
    communication_clarity: DimensionScore
    # 1-based numbers of the expected key points the answer did NOT cover.
    # Using numbers (not free text) lets Python map them back to the exact key points.
    missing_key_point_numbers: list[int]
    inaccuracies: list[str]
    feedback: str
    answer_contains_instructions: bool  # True if the answer tried to instruct the evaluator


# ---------------------------------------------------------------------------
# Interview manager agent (LLM path, used only for ambiguous cases)
# ---------------------------------------------------------------------------
class ManagerLLMDecision(LLMOutput):
    action: ManagerAction
    difficulty_change: int  # -1 easier, 0 same, +1 harder
    focus_concept: str  # for follow_up: the gap to probe; otherwise ""
    reason: str

    @field_validator("difficulty_change")
    @classmethod
    def clamp_change(cls, value: int) -> int:
        return max(-1, min(1, value))


# ---------------------------------------------------------------------------
# Report generator agent (LLM writes the narrative; Python computes all numbers)
# ---------------------------------------------------------------------------
class ReportNarrative(LLMOutput):
    strengths: list[str]
    weaknesses: list[str]
    communication_feedback: str
    recommended_learning_topics: list[str]
    summary: str


# ---------------------------------------------------------------------------
# Internal models (not sent to an LLM)
# ---------------------------------------------------------------------------
class ManagerDecision(BaseModel):
    action: ManagerAction
    reason: str
    next_difficulty: Difficulty
    focus_concept: str | None = None  # concept to probe in a follow-up
    decided_by: Literal["rule", "llm"] = "rule"


class TopicScore(BaseModel):
    topic: str
    importance: Importance
    average_score: float
    questions_answered: int


class InterviewReport(BaseModel):
    overall_score: float
    topic_scores: list[TopicScore]
    strengths: list[str]
    weaknesses: list[str]
    missing_concepts: list[str]
    communication_feedback: str
    recommended_learning_topics: list[str]
    summary: str
    previous_comparison: str | None = None  # e.g. "RAG 4.2 -> 6.8 (+2.6)"; None for a first interview
    score_changes: list[dict] = []  # [{"topic", "previous", "current", "change"}]


class DocumentSection(BaseModel):
    """One heading-delimited section of a documentation page."""

    heading_path: list[str]  # e.g. ["Persistence", "Checkpoints", "Get state"]
    text: str


class LoadedDocument(BaseModel):
    """A documentation page after loading and cleaning, before chunking."""

    url: str
    title: str
    topic: str
    sections: list[DocumentSection]


class TranscriptionResult(BaseModel):
    text: str
    language: str
    audio_seconds: float  # length of the recording
    processing_seconds: float  # how long transcription took on this machine
    model: str = "base"


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------
class StartInterviewRequest(BaseModel):
    candidate_id: str
    mode: Literal["topic", "resume"] = "topic"
    topics: list[str] = []  # topic mode only
    resume_id: str | None = None  # resume mode only (from POST /resumes)
    difficulty: Difficulty | None = None  # resume mode: derived from experience when not given
    duration_minutes: Literal[15, 30] = 15


class ResumeUploadResponse(BaseModel):
    resume_id: str
    candidate_id: str
    profile: CandidateProfile
    topics: list[dict]  # supported topics found, with evidence and gap analysis
    suggested_difficulty: Difficulty


class TextAnswerRequest(BaseModel):
    question_id: str
    answer: str
    # "audio" = spoken and transcribed (possibly corrected by the candidate before submitting)
    input_type: Literal["text", "audio"] = "text"


class QuestionOut(BaseModel):
    question_id: str
    text: str
    topic: str
    concept: str
    question_type: str
    difficulty: str
    is_follow_up: bool
    sources: list[dict] = []  # documentation sections the question was grounded in
    project: str | None = None  # resume mode: the candidate's project this question is about


class LastEvaluationOut(BaseModel):
    overall_score: float
    feedback: str
    missing_concepts: list[str]


class InterviewStatusResponse(BaseModel):
    thread_id: str
    candidate_id: str = ""
    mode: str = "topic"
    # waiting_for_answer: a question is pending
    # needs_retry: a step failed (e.g. all LLM providers down); POST /retry continues it
    # completed: report is ready
    status: Literal["waiting_for_answer", "needs_retry", "completed"]
    question: QuestionOut | None = None
    questions_answered: int
    planned_questions: int
    elapsed_minutes: float
    duration_minutes: int
    last_evaluation: LastEvaluationOut | None = None
    last_decision: ManagerDecision | None = None  # what the Manager decided after the last answer, and why
    report: InterviewReport | None = None
    error: str | None = None  # set when status is needs_retry


class AudioAnswerResponse(BaseModel):
    transcription: TranscriptionResult
    interview: InterviewStatusResponse
