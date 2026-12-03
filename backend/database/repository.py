"""All long-term memory queries (PostgreSQL).

Writes are idempotent (INSERT ... ON CONFLICT), because a LangGraph node can run
again after a failure or a resume, and must never create duplicate rows.
"""

import json

from psycopg.types.json import Jsonb

from backend.database.connection import get_pool


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------
def create_interview(interview_id: str, candidate_id: str, mode: str, topics: list[str],
                     difficulty: str, duration_minutes: int) -> None:
    with get_pool().connection() as conn:
        conn.execute("INSERT INTO candidates (candidate_id) VALUES (%s) ON CONFLICT DO NOTHING", (candidate_id,))
        conn.execute(
            """INSERT INTO interviews (interview_id, candidate_id, mode, topics, difficulty, duration_minutes)
               VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (interview_id) DO NOTHING""",
            (interview_id, candidate_id, mode, topics, difficulty, duration_minutes),
        )


def save_question(interview_id: str, candidate_id: str, question: dict, embedding: list[float]) -> None:
    with get_pool().connection() as conn:
        conn.execute(
            """INSERT INTO questions (question_id, interview_id, candidate_id, topic, concept, question_type,
                                      difficulty, is_follow_up, question_text, embedding)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (question_id) DO NOTHING""",
            (question["question_id"], interview_id, candidate_id, question["topic"], question["concept"],
             question["question_type"], question["difficulty"], question["is_follow_up"], question["text"], embedding),
        )


def save_evaluation(interview_id: str, candidate_id: str, question: dict, answer: str, input_type: str,
                    evaluation: dict) -> None:
    with get_pool().connection() as conn:
        conn.execute(
            """INSERT INTO evaluations (question_id, interview_id, candidate_id, topic, concept, answer_text,
                                        input_type, overall_score, scores, missing_concepts, feedback)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (question_id) DO NOTHING""",
            (question["question_id"], interview_id, candidate_id, question["topic"], question["concept"], answer,
             input_type, evaluation["overall_score"], Jsonb(evaluation["scores"]),
             Jsonb(evaluation["missing_concepts"]), evaluation["feedback"]),
        )


def complete_interview(interview_id: str, candidate_id: str, report: dict) -> None:
    with get_pool().connection() as conn:
        with conn.transaction():
            conn.execute(
                "UPDATE interviews SET completed_at = now(), overall_score = %s, report = %s WHERE interview_id = %s",
                (report["overall_score"], Jsonb(report), interview_id),
            )
            for item in report["topic_scores"]:
                conn.execute(
                    """INSERT INTO topic_scores (interview_id, candidate_id, topic, importance, average_score,
                                                 questions_answered)
                       VALUES (%s, %s, %s, %s, %s, %s)
                       ON CONFLICT (interview_id, topic) DO UPDATE SET average_score = EXCLUDED.average_score,
                           questions_answered = EXCLUDED.questions_answered""",
                    (interview_id, candidate_id, item["topic"], item["importance"], item["average_score"],
                     item["questions_answered"]),
                )


def save_resume(resume_id: str, candidate_id: str, profile: dict, job_description: str, topic_evidence: list[dict]) -> None:
    with get_pool().connection() as conn:
        conn.execute("INSERT INTO candidates (candidate_id) VALUES (%s) ON CONFLICT DO NOTHING", (candidate_id,))
        conn.execute(
            """INSERT INTO resumes (resume_id, candidate_id, profile, job_description, topic_evidence)
               VALUES (%s, %s, %s, %s, %s)""",
            (resume_id, candidate_id, Jsonb(profile), job_description, Jsonb(topic_evidence)),
        )


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------
def get_resume(resume_id: str) -> dict | None:
    with get_pool().connection() as conn:
        row = conn.execute(
            "SELECT resume_id, candidate_id, profile, job_description, topic_evidence FROM resumes WHERE resume_id = %s",
            (resume_id,),
        ).fetchone()
    return dict(row) if row else None


def get_completed_interviews(candidate_id: str, exclude_interview_id: str | None = None, limit: int = 5) -> list[dict]:
    """Most recent completed interviews first, with their reports."""
    with get_pool().connection() as conn:
        rows = conn.execute(
            """SELECT interview_id, topics, difficulty, duration_minutes, started_at, completed_at, overall_score, report
               FROM interviews
               WHERE candidate_id = %s AND completed_at IS NOT NULL AND interview_id IS DISTINCT FROM %s
               ORDER BY completed_at DESC LIMIT %s""",
            (candidate_id, exclude_interview_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def get_latest_topic_scores(candidate_id: str, topics: list[str], exclude_interview_id: str | None = None) -> dict[str, dict]:
    """For each topic, the score from the most recent completed interview that covered it."""
    with get_pool().connection() as conn:
        rows = conn.execute(
            """SELECT DISTINCT ON (t.topic) t.topic, t.average_score, t.questions_answered, i.completed_at
               FROM topic_scores t JOIN interviews i USING (interview_id)
               WHERE t.candidate_id = %s AND t.topic = ANY(%s) AND t.interview_id IS DISTINCT FROM %s
               ORDER BY t.topic, i.completed_at DESC""",
            (candidate_id, topics, exclude_interview_id),
        ).fetchall()
    return {row["topic"]: dict(row) for row in rows}


def get_concept_scores(candidate_id: str, topics: list[str], exclude_interview_id: str | None = None) -> list[dict]:
    """Average score per (topic, concept) over all previous interviews.

    Only main questions count: a follow-up's "concept" is a missed key point sentence,
    not a catalogue concept.
    """
    with get_pool().connection() as conn:
        rows = conn.execute(
            """SELECT e.topic, e.concept, AVG(e.overall_score)::REAL AS average_score, COUNT(*) AS answers,
                      MAX(e.created_at) AS last_seen
               FROM evaluations e JOIN questions q USING (question_id)
               WHERE e.candidate_id = %s AND e.topic = ANY(%s) AND e.interview_id IS DISTINCT FROM %s
                 AND NOT q.is_follow_up
               GROUP BY e.topic, e.concept ORDER BY average_score ASC""",
            (candidate_id, topics, exclude_interview_id),
        ).fetchall()
    return [dict(row) for row in rows]


def get_previous_questions(candidate_id: str, topic: str | None = None, exclude_interview_id: str | None = None,
                           limit: int = 300) -> list[dict]:
    """Questions asked to this candidate in earlier interviews, with embeddings."""
    with get_pool().connection() as conn:
        rows = conn.execute(
            """SELECT question_id, topic, concept, question_text, embedding FROM questions
               WHERE candidate_id = %s AND (%s::TEXT IS NULL OR topic = %s) AND interview_id IS DISTINCT FROM %s
               ORDER BY asked_at DESC LIMIT %s""",
            (candidate_id, topic, topic, exclude_interview_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def get_interview_history(candidate_id: str, limit: int = 20) -> list[dict]:
    """Every interview of a candidate (completed or not), newest first, for the history API."""
    with get_pool().connection() as conn:
        rows = conn.execute(
            """SELECT interview_id, mode, topics, difficulty, duration_minutes, started_at, completed_at, overall_score,
                      (SELECT COUNT(*) FROM evaluations e WHERE e.interview_id = i.interview_id) AS answers
               FROM interviews i WHERE candidate_id = %s ORDER BY started_at DESC LIMIT %s""",
            (candidate_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def get_interview_detail(candidate_id: str, interview_id: str) -> dict | None:
    """One interview with its report and every question, answer and evaluation (in order)."""
    with get_pool().connection() as conn:
        interview = conn.execute(
            """SELECT interview_id, mode, topics, difficulty, duration_minutes, started_at, completed_at,
                      overall_score, report
               FROM interviews WHERE interview_id = %s AND candidate_id = %s""",
            (interview_id, candidate_id),
        ).fetchone()
        if interview is None:
            return None
        questions = conn.execute(
            """SELECT q.question_id, q.topic, q.concept, q.question_type, q.difficulty, q.is_follow_up,
                      q.question_text, e.answer_text, e.input_type, e.overall_score, e.scores,
                      e.missing_concepts, e.feedback
               FROM questions q LEFT JOIN evaluations e USING (question_id)
               WHERE q.interview_id = %s ORDER BY q.asked_at""",
            (interview_id,),
        ).fetchall()
    return {**dict(interview), "questions": [dict(row) for row in questions]}


def get_topic_score_trend(candidate_id: str) -> list[dict]:
    """All topic scores of a candidate in time order (for progress charts)."""
    with get_pool().connection() as conn:
        rows = conn.execute(
            """SELECT t.topic, t.average_score, i.completed_at, t.interview_id
               FROM topic_scores t JOIN interviews i USING (interview_id)
               WHERE t.candidate_id = %s ORDER BY i.completed_at""",
            (candidate_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def to_json_safe(rows: list[dict]) -> list[dict]:
    """Make datetimes JSON-serialisable for the API."""
    return json.loads(json.dumps(rows, default=str))
