"""Shared test fixtures.

- Tests use a separate database, voice_interviewer_test, on your local Postgres.
- LLM calls are replaced by a FakeLLM unless a test is marked `live`.
"""

import os

# Must be set before backend settings are first loaded.
os.environ["POSTGRES_DB"] = "voice_interviewer_test"
os.environ["LLM_RETRY_BACKOFF_SECONDS"] = "0"
os.environ["PRELOAD_WHISPER"] = "false"
os.environ["PREFETCH_QUESTION_AUDIO"] = "false"  # no Edge TTS network calls in unit tests

import pytest  # noqa: E402

from backend.config import get_settings  # noqa: E402
from backend.database.connection import create_pool, create_schema, ensure_database_exists, set_pool  # noqa: E402
from backend.graph.checkpointer import create_checkpointer  # noqa: E402
from backend.graph.workflow import build_graph  # noqa: E402
from backend.schemas import (  # noqa: E402
    CandidateProfile,
    DimensionScore,
    Evaluation,
    GeneratedQuestion,
    InterviewPlan,
    ManagerLLMDecision,
    PlannedTopic,
    ReportNarrative,
)
from backend.services import llm_service  # noqa: E402

get_settings.cache_clear()


# A typical junior profile: strong Python + FastAPI, a little RAG; the job requires RAG and LangGraph.
SAMPLE_PROFILE = {
    "skills": ["REST APIs", "unit testing"],
    "programming_languages": ["Python", "SQL"],
    "frameworks_and_tools": ["FastAPI", "Django", "pandas", "pytest", "PostgreSQL"],
    "projects": [
        {"name": "Order API", "summary": "Built a FastAPI service for orders with Pydantic validation.",
         "technologies": ["Python", "FastAPI", "PostgreSQL"]},
        {"name": "Docs chatbot", "summary": "Prototype chatbot answering questions over company docs.",
         "technologies": ["Python", "ChromaDB"]},
    ],
    "years_of_experience": 1.5,
    "experience_summary": "Backend developer building Python APIs.",
    "job_required_skills": ["RAG", "LangGraph", "Python"],
    "job_nice_to_have_skills": ["FastAPI"],
}


class FakeLLM:
    """Stands in for Gemini/Groq/Cohere. Returns valid, predictable objects per schema.

    Set `score` to control how good every evaluated answer is.
    Set `fail` to True to make every call raise (simulates all providers down).
    `calls` counts calls per schema name.
    """

    def __init__(self):
        self.score = 6
        self.missing = []
        self.fail = False
        self.calls = {}
        self.question_counter = 0
        self.topics = ["Python"]
        self.manager_action = "next_question"  # what the fake Manager LLM decides
        self.manager_difficulty_change = 0
        self.manager_focus = ""
        self.profile = SAMPLE_PROFILE  # what the fake resume extraction returns

    def respond(self, schema, messages):
        self.calls[schema.__name__] = self.calls.get(schema.__name__, 0) + 1
        self.last_messages = messages
        if self.fail:
            raise llm_service.AllProvidersFailedError("simulated outage")
        if schema is InterviewPlan:
            return InterviewPlan(
                topics=[
                    PlannedTopic(
                        name=topic,
                        importance="critical" if index == 0 else "medium",
                        target_concepts=[f"{topic} concept {n}" for n in range(1, 4)],
                        rationale="test",
                    )
                    for index, topic in enumerate(self.topics)
                ],
                strategy="test strategy",
            )
        if schema is GeneratedQuestion:
            self.question_counter += 1
            return GeneratedQuestion(
                question=f"Test question number {self.question_counter}?",
                question_type="conceptual",
                concept="llm concept",
                expected_key_points=["point one", "point two", "point three"],
            )
        if schema is Evaluation:
            dimension = DimensionScore(score=self.score, reason="test")
            return Evaluation(
                correctness=dimension, relevance=dimension, technical_depth=dimension,
                communication_clarity=dimension, missing_key_point_numbers=self.missing,
                inaccuracies=[], feedback="test feedback", answer_contains_instructions=False,
            )
        if schema is CandidateProfile:
            return CandidateProfile(**self.profile)
        if schema is ManagerLLMDecision:
            return ManagerLLMDecision(action=self.manager_action, difficulty_change=self.manager_difficulty_change,
                                      focus_concept=self.manager_focus, reason="fake LLM judgement")
        if schema is ReportNarrative:
            return ReportNarrative(
                strengths=["s"], weaknesses=["w"], communication_feedback="c",
                recommended_learning_topics=["r"], summary="summary",
            )
        raise AssertionError(f"Unexpected schema {schema}")


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()

    def fake_generate_structured(messages, output_model, agent_name, providers=None):
        return fake.respond(output_model, messages)

    monkeypatch.setattr(llm_service, "generate_structured", fake_generate_structured)
    return fake


@pytest.fixture(autouse=True)
def no_documentation_search(monkeypatch, request):
    """Agent/graph/API tests do not need the real ChromaDB index; RAG tests opt out."""
    if "uses_knowledge_base" in request.keywords:
        return
    from backend.tools import knowledge_tools

    monkeypatch.setattr(knowledge_tools, "search_documentation", lambda *args, **kwargs: [])


@pytest.fixture(autouse=True)
def simple_question_embeddings(monkeypatch, request):
    """Most tests use FakeLLM questions ("Test question number N?") that look alike, so the
    real duplicate detector would reject them. Use a cheap unique vector per text instead;
    duplicate-detection tests opt out and use the real embedding model."""
    if "uses_real_embeddings" in request.keywords:
        return
    from backend.tools import question_tools

    def fake_embedding(text: str) -> list[float]:
        vector = [0.0] * 8
        vector[hash(text) % 8] = 1.0
        return vector

    monkeypatch.setattr(question_tools, "embed_question", fake_embedding)
    monkeypatch.setattr(question_tools, "find_duplicate", lambda *args, **kwargs: None)


@pytest.fixture(scope="session")
def db_pool():
    settings = get_settings()
    ensure_database_exists(settings)
    pool = create_pool(settings)
    set_pool(pool)
    create_schema(pool)
    yield pool
    pool.close()


@pytest.fixture
def graph(db_pool):
    return build_graph(create_checkpointer(db_pool))
