"""Application settings, loaded once from environment variables / the .env file."""

from functools import lru_cache
from pathlib import Path

from psycopg.conninfo import make_conninfo
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Technical domains supported initially (spec section 4).
# Adding a domain later means adding it here and to the knowledge base (Phase 2).
AVAILABLE_TOPICS = [
    "Python",
    "Machine Learning",
    "RAG",
    "LangChain and LangGraph",
    "FastAPI",
]

DIFFICULTY_LEVELS = ["easy", "medium", "hard"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    # LLM providers, in priority order
    primary_llm: str = "gemini"
    fallback_llm_1: str = "groq"
    fallback_llm_2: str = "cohere"

    gemini_api_key: str = ""
    groq_api_key: str = ""
    cohere_api_key: str = ""

    gemini_model: str = "gemini-3.5-flash-lite"
    groq_model: str = "openai/gpt-oss-120b"
    cohere_model: str = "command-a-03-2025"

    llm_timeout_seconds: float = 30
    llm_max_retries_per_provider: int = 1
    llm_retry_backoff_seconds: float = 2

    # PostgreSQL (checkpointer now, long-term memory from Phase 5)
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "postgres"
    postgres_password: str = ""
    postgres_db: str = "voice_interviewer"

    # Interview rules used by the Manager agent
    follow_up_threshold: float = 5.0  # overall score below this may trigger a follow-up
    increase_difficulty_threshold: float = 8.0  # overall score at or above this raises difficulty
    max_follow_ups_per_question: int = 1
    max_extra_follow_ups_per_interview: int = 3  # follow-ups allowed on top of the planned questions
    max_llm_manager_decisions: int = 4  # cap on LLM calls by the Manager per interview (cost control)
    min_time_fraction_for_next_question: float = 0.6  # finish if less than 60% of an average turn remains

    # Knowledge base (RAG). Chunk size/overlap are in characters; chosen by the
    # retrieval evaluation (evaluation/evaluate_system.py), not assumed.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_size: int = 1200
    chunk_overlap: int = 200
    retrieval_top_k: int = 3
    chroma_path: Path = PROJECT_ROOT / "data" / "chroma"
    knowledge_raw_path: Path = PROJECT_ROOT / "data" / "knowledge_base"

    # Semantic duplicate-question detection (cosine similarity of bge-small embeddings).
    # Calibrated on sample pairs: paraphrases 0.94-0.95, related questions on different
    # sub-concepts 0.69-0.90 (see PROJECT_STATUS.md, Phase 5).
    duplicate_threshold: float = 0.93  # always a duplicate at or above this
    same_concept_duplicate_threshold: float = 0.90  # duplicate if it also tests the same concept

    # Voice
    tts_voice: str = "en-US-AndrewNeural"  # any Edge TTS voice name (edge-tts --list-voices)
    whisper_model: str = "base"  # "base" (faster) or "small" (more accurate)
    whisper_compute_type: str = "int8"  # int8 = fast CPU inference
    whisper_beam_size: int = 1  # 1 = greedy decoding, fastest on CPU
    preload_whisper: bool = True  # load the Whisper model at API startup
    prefetch_question_audio: bool = True  # generate each new question's speech in the background

    backend_url: str = "http://localhost:8000"
    log_level: str = "INFO"

    @property
    def provider_order(self) -> list[str]:
        return [self.primary_llm, self.fallback_llm_1, self.fallback_llm_2]

    def postgres_conninfo(self, database: str | None = None) -> str:
        # make_conninfo quotes values safely (passwords may contain spaces or symbols)
        return make_conninfo(
            host=self.postgres_host,
            port=self.postgres_port,
            user=self.postgres_user,
            password=self.postgres_password,
            dbname=database or self.postgres_db,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
