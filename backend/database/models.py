"""Long-term memory tables (PostgreSQL).

Plain SQL instead of an ORM: five small tables, and the queries in repository.py
are easier to read and explain than ORM mappings.

Responsibilities (kept separate on purpose):
- LangGraph checkpointer tables (created by PostgresSaver.setup()): the full state of
  an interview IN PROGRESS, keyed by thread_id. Needed for pause/resume and restarts.
- These tables: FACTS that outlive one interview (what was asked, how it was scored,
  topic scores, summaries), keyed by candidate_id. Used to personalise the next
  interview, avoid repeated questions and compare progress.

Question embeddings are stored as REAL[] and compared in Python (cosine), because a
candidate has at most a few hundred past questions: no vector extension needed.
"""

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS candidates (
    candidate_id    TEXT PRIMARY KEY,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS interviews (
    interview_id     TEXT PRIMARY KEY,               -- = LangGraph thread_id
    candidate_id     TEXT NOT NULL REFERENCES candidates(candidate_id),
    mode             TEXT NOT NULL,
    topics           TEXT[] NOT NULL,
    difficulty       TEXT NOT NULL,
    duration_minutes INTEGER NOT NULL,
    started_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at     TIMESTAMPTZ,
    overall_score    REAL,
    report           JSONB                            -- full InterviewReport
);
CREATE INDEX IF NOT EXISTS interviews_candidate_idx ON interviews (candidate_id, started_at);

CREATE TABLE IF NOT EXISTS questions (
    question_id      TEXT PRIMARY KEY,
    interview_id     TEXT NOT NULL REFERENCES interviews(interview_id),
    candidate_id     TEXT NOT NULL,
    topic            TEXT NOT NULL,
    concept          TEXT NOT NULL,
    question_type    TEXT NOT NULL,
    difficulty       TEXT NOT NULL,
    is_follow_up     BOOLEAN NOT NULL,
    question_text    TEXT NOT NULL,
    embedding        REAL[] NOT NULL,                 -- bge-small, normalised
    asked_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS questions_candidate_idx ON questions (candidate_id, topic);

CREATE TABLE IF NOT EXISTS evaluations (
    question_id      TEXT PRIMARY KEY REFERENCES questions(question_id),
    interview_id     TEXT NOT NULL REFERENCES interviews(interview_id),
    candidate_id     TEXT NOT NULL,
    topic            TEXT NOT NULL,
    concept          TEXT NOT NULL,
    answer_text      TEXT NOT NULL,
    input_type       TEXT NOT NULL,
    overall_score    REAL NOT NULL,
    scores           JSONB NOT NULL,
    missing_concepts JSONB NOT NULL,
    feedback         TEXT NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS evaluations_candidate_idx ON evaluations (candidate_id, topic);

-- Resume mode: only the extracted profile and the job description are stored,
-- never the raw resume text or the PDF file.
CREATE TABLE IF NOT EXISTS resumes (
    resume_id        TEXT PRIMARY KEY,
    candidate_id     TEXT NOT NULL REFERENCES candidates(candidate_id),
    profile          JSONB NOT NULL,
    job_description  TEXT NOT NULL DEFAULT '',
    topic_evidence   JSONB NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS topic_scores (
    interview_id       TEXT NOT NULL REFERENCES interviews(interview_id),
    candidate_id       TEXT NOT NULL,
    topic              TEXT NOT NULL,
    importance         TEXT NOT NULL,
    average_score      REAL NOT NULL,
    questions_answered INTEGER NOT NULL,
    PRIMARY KEY (interview_id, topic)
);
"""
