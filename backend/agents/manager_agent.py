"""Agent 4: Interview Manager.

Decides what happens after each evaluated answer: follow_up, next_question,
next_topic or finish. Its decision drives the LangGraph conditional edge.

Phase 1 uses deterministic rules only, checked in this order:
  1. Time budget used up                         -> finish
  2. Weak answer on a critical/high topic with
     missing key points, follow-up budget left    -> follow_up (probe the first gap)
  3. Planned number of main questions reached     -> finish
  4. Topic quota reached, or all target concepts
     of the topic answered well                   -> next_topic (or finish if none left)
  5. Otherwise                                    -> next_question
Difficulty goes up after a strong answer and down after a weak one.

Rules are cheap, predictable and unit-testable. Phase 4 adds an LLM call for
genuinely ambiguous cases (e.g. a mid-range score with time left) and keeps
these rules for the obvious ones.
"""

import time

from backend.config import DIFFICULTY_LEVELS, Settings
from backend.schemas import ManagerDecision


def decide_next_step(state: dict, settings: Settings, now: float | None = None) -> dict:
    """Return the state update: last_decision, current_topic_index, current_difficulty."""
    now = time.time() if now is None else now
    history = state["qa_history"]
    last = history[-1]
    score = last["evaluation"]["overall_score"]
    topics = state["plan"]["topics"]
    topic_index = state["current_topic_index"]
    topic = topics[topic_index]
    difficulty = state["current_difficulty"]

    elapsed_seconds = now - state["started_at"]
    main_questions = [record for record in history if not record["question"]["is_follow_up"]]
    follow_ups_total = len(history) - len(main_questions)

    # 1. Time budget
    if elapsed_seconds >= state["duration_minutes"] * 60:
        return _result(ManagerDecision(action="finish", reason="Interview time is up.", next_difficulty=difficulty), topic_index)

    # 2. Follow-up on a weak answer to an important topic
    missing = last["evaluation"]["missing_concepts"]
    if (
        score < settings.follow_up_threshold
        and topic["importance"] in ("critical", "high")
        and missing
        and _trailing_follow_ups(history) < settings.max_follow_ups_per_question
        and follow_ups_total < settings.max_extra_follow_ups_per_interview
    ):
        decision = ManagerDecision(
            action="follow_up",
            reason=f"Score {score} is below {settings.follow_up_threshold} on a {topic['importance']} topic; probing a missed point.",
            next_difficulty=difficulty,
            focus_concept=missing[0],
        )
        return _result(decision, topic_index)

    new_difficulty = adjust_difficulty(difficulty, score, settings)

    # 3. Total question budget
    if len(main_questions) >= state["plan"]["total_questions"]:
        return _result(
            ManagerDecision(action="finish", reason="Planned number of questions reached.", next_difficulty=new_difficulty),
            topic_index,
        )

    # 4. Topic finished?
    topic_main = [record for record in main_questions if record["question"]["topic"] == topic["name"]]
    quota_reached = len(topic_main) >= topic["question_quota"]
    concepts_covered = _all_target_concepts_answered_well(topic, topic_main, settings)
    if quota_reached or concepts_covered:
        reason = "Topic question quota reached." if quota_reached else "All target concepts of the topic answered well."
        if topic_index + 1 < len(topics):
            # A new topic starts at the candidate's requested difficulty again.
            return _result(
                ManagerDecision(action="next_topic", reason=reason, next_difficulty=state["start_difficulty"]),
                topic_index + 1,
            )
        return _result(
            ManagerDecision(action="finish", reason=reason + " No topics left.", next_difficulty=new_difficulty),
            topic_index,
        )

    # 5. Continue the current topic
    return _result(
        ManagerDecision(action="next_question", reason=f"Continue {topic['name']} (score {score}).", next_difficulty=new_difficulty),
        topic_index,
    )


def adjust_difficulty(current: str, score: float, settings: Settings) -> str:
    """Move one level up after a strong answer, one level down after a weak one."""
    index = DIFFICULTY_LEVELS.index(current)
    if score >= settings.increase_difficulty_threshold:
        index = min(index + 1, len(DIFFICULTY_LEVELS) - 1)
    elif score < settings.follow_up_threshold:
        index = max(index - 1, 0)
    return DIFFICULTY_LEVELS[index]


def _trailing_follow_ups(history: list[dict]) -> int:
    """How many follow-ups were asked in a row on the current question."""
    count = 0
    for record in reversed(history):
        if not record["question"]["is_follow_up"]:
            break
        count += 1
    return count


def _all_target_concepts_answered_well(topic: dict, topic_main: list[dict], settings: Settings) -> bool:
    answered_well = {
        record["question"]["concept"].strip().lower()
        for record in topic_main
        if record["evaluation"]["overall_score"] >= settings.follow_up_threshold
    }
    return all(concept.strip().lower() in answered_well for concept in topic["target_concepts"])


def _result(decision: ManagerDecision, topic_index: int) -> dict:
    return {
        "last_decision": decision.model_dump(),
        "current_topic_index": topic_index,
        "current_difficulty": decision.next_difficulty,
    }
