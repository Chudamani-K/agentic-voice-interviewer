"""Long-term memory tests: PostgreSQL repository, candidate history, duplicate detection,
personalised planning, previous-interview comparison, and the history API."""

import uuid

import pytest
from fastapi.testclient import TestClient

from backend.agents import planner_agent, question_agent
from backend.database import repository
from backend.database.connection import set_pool
from backend.schemas import PlannedTopic, StartInterviewRequest
from backend.services import interview_service
from backend.tools import memory_tools, question_tools


def _new_candidate() -> str:
    return f"test-{uuid.uuid4()}"


def _question(topic="Python", concept="Generators", follow_up=False):
    return {"question_id": str(uuid.uuid4()), "topic": topic, "concept": concept, "question_type": "conceptual",
            "difficulty": "medium", "is_follow_up": follow_up, "text": f"Question about {concept}?"}


def _store_interview(candidate, scores_by_concept, topic="Python", follow_up_concept=None):
    """Create a completed interview with one main question per concept and the given scores."""
    interview_id = str(uuid.uuid4())
    repository.create_interview(interview_id, candidate, "topic", [topic], "medium", 15)
    for concept, score in scores_by_concept.items():
        question = _question(topic, concept)
        repository.save_question(interview_id, candidate, question, [0.1] * 4)
        repository.save_evaluation(interview_id, candidate, question, "answer", "text",
                                   {"overall_score": score, "scores": {}, "missing_concepts": [], "feedback": "f"})
    if follow_up_concept:
        question = _question(topic, follow_up_concept, follow_up=True)
        repository.save_question(interview_id, candidate, question, [0.1] * 4)
        repository.save_evaluation(interview_id, candidate, question, "answer", "text",
                                   {"overall_score": 0.0, "scores": {}, "missing_concepts": [], "feedback": "f"})
    average = round(sum(scores_by_concept.values()) / len(scores_by_concept), 1)
    report = {"overall_score": average, "summary": f"Summary {average}",
              "topic_scores": [{"topic": topic, "importance": "critical", "average_score": average,
                                "questions_answered": len(scores_by_concept)}]}
    repository.complete_interview(interview_id, candidate, report)
    return interview_id


# ------------------------------------------------------------------ repository + memory tools
def test_new_candidate_has_empty_history(db_pool):
    assert memory_tools.retrieve_candidate_history(_new_candidate(), ["Python"]) == memory_tools.empty_history()


def test_history_finds_weak_and_strong_concepts(db_pool):
    candidate = _new_candidate()
    _store_interview(candidate, {"Generators": 3.0, "Decorators": 9.0, "Classes": 6.0},
                     follow_up_concept="a long missed key point sentence")
    history = memory_tools.retrieve_candidate_history(candidate, ["Python"])
    assert history["previous_interviews"] == 1
    assert history["weak_concepts"] == {"Python": ["Generators"]}  # follow-up 0.0 not counted as a concept
    assert history["strong_concepts"] == {"Python": ["Decorators"]}
    assert history["topic_scores"] == {"Python": 6.0}
    assert history["summaries"] == ["Summary 6.0"]


def test_latest_topic_score_wins(db_pool):
    candidate = _new_candidate()
    _store_interview(candidate, {"Generators": 2.0})
    _store_interview(candidate, {"Generators": 8.0})
    assert memory_tools.retrieve_candidate_history(candidate, ["Python"])["topic_scores"] == {"Python": 8.0}


def test_writes_are_idempotent(db_pool):
    candidate = _new_candidate()
    interview_id = str(uuid.uuid4())
    repository.create_interview(interview_id, candidate, "topic", ["Python"], "medium", 15)
    repository.create_interview(interview_id, candidate, "topic", ["Python"], "medium", 15)  # node re-run
    question = _question()
    repository.save_question(interview_id, candidate, question, [0.5] * 4)
    repository.save_question(interview_id, candidate, question, [0.5] * 4)
    assert len(repository.get_previous_questions(candidate)) == 1
    assert repository.get_previous_questions(candidate)[0]["embedding"] == [0.5] * 4


def test_database_failure_gives_empty_history(monkeypatch):
    def broken(*args, **kwargs):
        raise ConnectionError("database down")

    monkeypatch.setattr(repository, "get_completed_interviews", broken)
    assert memory_tools.retrieve_candidate_history("anyone", ["Python"]) == memory_tools.empty_history()


def test_compare_with_previous():
    current = [{"topic": "RAG", "average_score": 6.8}, {"topic": "Python", "average_score": 7.0}]
    changes = memory_tools.compare_with_previous(current, {"RAG": 4.2})
    assert changes == [{"topic": "RAG", "previous": 4.2, "current": 6.8, "change": 2.6}]
    assert memory_tools.describe_changes(changes) == "RAG 4.2 -> 6.8 (+2.6)"
    assert memory_tools.describe_changes([]) is None


# ------------------------------------------------------------------ personalised planning
def test_planner_retests_weak_concepts_and_raises_importance():
    topics = [PlannedTopic(name="Python", importance="medium", target_concepts=["Decorators", "Generators"], rationale="r"),
              PlannedTopic(name="RAG", importance="low", target_concepts=["Chunking"], rationale="r")]
    history = {"weak_concepts": {"Python": ["Generators", "Context managers"]}, "topic_scores": {"Python": 3.5, "RAG": 7.0}}
    updated = planner_agent.apply_history(topics, history)
    assert updated[0].target_concepts == ["Generators", "Context managers", "Decorators"]
    assert updated[0].importance == "high"  # scored below 5 last time
    assert updated[1].importance == "low"  # did fine: unchanged


def test_planner_prompt_mentions_history(fake_llm):
    history = {"previous_interviews": 2, "last_overall_score": 5.5, "topic_scores": {"Python": 4.0},
               "weak_concepts": {"Python": ["Generators"]}, "strong_concepts": {}}
    planner_agent.create_plan(["Python"], "medium", 15, history=history)
    prompt = fake_llm.last_messages[1].content
    assert "2 previous interview(s)" in prompt and "Python weak concepts: Generators" in prompt


# ------------------------------------------------------------------ duplicate detection
@pytest.mark.uses_real_embeddings
def test_paraphrase_is_duplicate_but_related_question_is_not():
    previous_text = "What is a Python generator and how does it differ from a function returning a list?"
    previous = [{"text": previous_text, "concept": "Iterators and generators",
                 "embedding": question_tools.embed_question(previous_text)}]
    paraphrase = question_tools.embed_question(
        "How do generators in Python differ from normal functions that build and return a list?")
    related = question_tools.embed_question("How do Python decorators work and when would you use functools.wraps?")
    duplicate = question_tools.find_duplicate(paraphrase, "Iterators and generators", previous)
    assert duplicate is not None and duplicate["similarity"] >= 0.9
    assert question_tools.find_duplicate(related, "Decorators and closures", previous) is None


def _question_state(candidate):
    return {
        "thread_id": str(uuid.uuid4()), "candidate_id": candidate,
        "plan": {"topics": [{"name": "Python", "importance": "critical", "target_concepts": ["Generators", "Decorators"],
                             "rationale": "r", "question_quota": 3}]},
        "current_topic_index": 0, "current_difficulty": "medium", "qa_history": [], "last_decision": None,
    }


def test_duplicate_question_is_regenerated_with_avoid_note(fake_llm, monkeypatch, db_pool):
    results = iter([{"text": "Old question?", "concept": "Generators", "similarity": 0.97}, None])
    monkeypatch.setattr(question_tools, "find_duplicate", lambda *args: next(results))
    question = question_agent.generate_question(_question_state(_new_candidate()))
    assert fake_llm.calls["GeneratedQuestion"] == 2
    assert "too similar to a question this candidate was already asked" in fake_llm.last_messages[1].content
    assert question["duplicates_rejected"] == 1
    assert question["concept"] == "Generators"


def test_second_duplicate_switches_concept(fake_llm, monkeypatch, db_pool):
    duplicate = {"text": "Old question?", "concept": "Generators", "similarity": 0.97}
    results = iter([duplicate, duplicate, None])
    monkeypatch.setattr(question_tools, "find_duplicate", lambda *args: next(results))
    question = question_agent.generate_question(_question_state(_new_candidate()))
    assert fake_llm.calls["GeneratedQuestion"] == 3
    assert question["concept"] == "Decorators"
    assert question["duplicates_rejected"] == 2


def test_previous_interview_questions_are_checked(db_pool):
    candidate = _new_candidate()
    _store_interview(candidate, {"Generators": 5.0})
    state = {"candidate_id": candidate, "thread_id": str(uuid.uuid4()), "qa_history": []}
    previous = question_tools.get_previous_questions(state, "Python")
    assert [item["text"] for item in previous] == ["Question about Generators?"]


# ------------------------------------------------------------------ end to end: two interviews
def _run_interview(graph, candidate):
    request = StartInterviewRequest(candidate_id=candidate, topics=["Python"], duration_minutes=15)
    status = interview_service.start_interview(graph, request)
    while status.status == "waiting_for_answer":
        status = interview_service.submit_answer(graph, status.thread_id, status.question.question_id,
                                                 "A full answer with enough words to be evaluated.")
    return status


def test_second_interview_uses_memory_and_compares_scores(graph, fake_llm):
    candidate = _new_candidate()
    fake_llm.score = 4  # weak first interview (follow-ups happen too)
    first = _run_interview(graph, candidate)
    assert first.report.previous_comparison is None

    fake_llm.score = 8
    second = _run_interview(graph, candidate)
    assert second.report.score_changes[0]["previous"] == first.report.topic_scores[0].average_score
    assert second.report.score_changes[0]["change"] > 0
    assert "Python" in second.report.previous_comparison

    state = graph.get_state({"configurable": {"thread_id": second.thread_id}}).values
    assert state["candidate_history"]["previous_interviews"] == 1
    assert state["plan"]["topics"][0]["target_concepts"][0] in state["candidate_history"]["weak_concepts"]["Python"]

    stored = repository.get_interview_history(candidate)
    assert len(stored) == 2 and all(row["completed_at"] for row in stored)
    assert stored[0]["answers"] == second.questions_answered


def test_history_api(graph, fake_llm, db_pool):
    from backend.main import app

    candidate = _new_candidate()
    _run_interview(graph, candidate)
    with TestClient(app) as client:
        interviews = client.get(f"/candidates/{candidate}/interviews").json()
        progress = client.get(f"/candidates/{candidate}/progress").json()
        detail = client.get(f"/candidates/{candidate}/interviews/{interviews[0]['interview_id']}").json()
        other = client.get(f"/candidates/someone-else/interviews/{interviews[0]['interview_id']}")
    set_pool(db_pool)
    assert len(interviews) == 1 and interviews[0]["overall_score"] is not None
    assert progress["previous_interviews"] == 1 and progress["topic_score_trend"][0]["topic"] == "Python"
    assert detail["report"]["overall_score"] == interviews[0]["overall_score"]
    assert len(detail["questions"]) == interviews[0]["answers"]
    first = detail["questions"][0]
    assert first["question_text"] and first["answer_text"] and first["feedback"] == "test feedback"
    assert other.status_code == 404  # another candidate cannot open it
