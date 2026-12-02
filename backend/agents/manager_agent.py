"""Agent 4: Interview Manager (hybrid: Python rules + LLM for ambiguous cases).

Decides what happens after each evaluated answer: follow_up, next_question,
next_topic or finish. Its structured decision drives the LangGraph conditional edge.

Order of checks (first match wins):
  1. Time is up                                          -> finish          (rule)
  2. Not enough time left for another question           -> finish          (rule)
  3. Weak answer (< follow-up threshold) on a critical/
     high topic, with missed key points, follow-up budget -> follow_up       (rule)
  4. AMBIGUOUS: mid-range answer (between the follow-up
     and "strong" thresholds) on a critical/high topic with
     missed points, OR a passing answer that contains a
     technical inaccuracy                                 -> LLM decides     (llm)
     The LLM may only choose from actions the rules allow; its
     answer is validated, LLM calls are capped per interview,
     and any failure falls back to the rules below.
  5. Planned number of main questions reached            -> finish          (rule)
  6. Topic quota reached, or every target concept of the
     topic answered well                                  -> next_topic (most important
                                                             remaining topic) or finish
  7. Otherwise                                           -> next_question   (rule)

Difficulty (rules): up one level after a strong answer, down one after a weak one;
on the LLM path the LLM's difficulty_change is used instead. A new topic starts at
the candidate's requested difficulty.

Why hybrid: rules are free, instant, predictable and unit-testable, so they handle
everything obvious. The LLM is only used where contextual judgement adds value
(is this gap worth probing?), which keeps free-tier usage low.
"""

import logging
import time

from langchain_core.messages import HumanMessage, SystemMessage

from backend.config import DIFFICULTY_LEVELS, Settings
from backend.prompts.manager_prompts import MANAGER_SYSTEM_PROMPT, MANAGER_USER_PROMPT
from backend.schemas import ManagerDecision, ManagerLLMDecision
from backend.services import llm_service
from backend.tools.evaluation_tools import IMPORTANCE_WEIGHTS, topic_scores

logger = logging.getLogger("manager")

IMPORTANT = ("critical", "high")


def decide_next_step(state: dict, settings: Settings, now: float | None = None) -> dict:
    """Return the state update: last_decision, current_topic_index, current_difficulty,
    completed_topics, llm_manager_calls and one manager_log entry."""
    context = _build_context(state, settings, time.time() if now is None else now)
    decision, llm_called = _decide(context, state, settings)

    new_index = context["topic_index"]
    completed = list(state.get("completed_topics", []))
    if decision.action == "next_topic":
        completed.append(context["topic"]["name"])
        new_index = next_topic_index(state["plan"]["topics"], completed)

    return {
        "last_decision": decision.model_dump(),
        "current_topic_index": new_index,
        "current_difficulty": decision.next_difficulty,
        "completed_topics": completed,
        "llm_manager_calls": state.get("llm_manager_calls", 0) + (1 if llm_called else 0),
        "manager_log": [{
            "answer_number": len(state["qa_history"]),
            "action": decision.action,
            "decided_by": decision.decided_by,
            "reason": decision.reason,
            "difficulty": decision.next_difficulty,
        }],
    }


# ---------------------------------------------------------------------------
# Decision logic
# ---------------------------------------------------------------------------
def _decide(context: dict, state: dict, settings: Settings) -> tuple[ManagerDecision, bool]:
    """Returns (decision, whether an LLM call was made)."""
    score, topic, difficulty = context["score"], context["topic"], context["difficulty"]

    # 1. Time is up
    if context["seconds_left"] <= 0:
        return _rule("finish", "Interview time is up.", difficulty), False

    # 2. Not enough time for another full question
    if context["avg_turn_seconds"] and context["seconds_left"] < settings.min_time_fraction_for_next_question * context["avg_turn_seconds"]:
        return _rule("finish", "Not enough time left for another question.", difficulty), False

    # 3. Weak answer on an important topic -> follow-up on the first missed point
    if score < settings.follow_up_threshold and topic["importance"] in IMPORTANT and context["missing"] and context["can_follow_up"]:
        return _rule(
            "follow_up",
            f"Score {score} is below {settings.follow_up_threshold} on a {topic['importance']} topic; probing a missed point.",
            difficulty, focus=context["missing"][0],
        ), False

    # 4. Ambiguous -> ask the LLM (within limits)
    ambiguity = detect_ambiguity(context, settings)
    if ambiguity and state.get("llm_manager_calls", 0) < settings.max_llm_manager_decisions:
        decision = _ask_llm(context, ambiguity, settings)
        if decision is not None:
            return decision, True
        # LLM failed or answered with something not allowed: fall through to the rules, but
        # the call was still made, so it counts against the cap.
        rule_decision = _rules_after_ambiguity(context, settings)
        return rule_decision.model_copy(update={"reason": rule_decision.reason + " (LLM decision unavailable)"}), True

    return _rules_after_ambiguity(context, settings), False


def _rules_after_ambiguity(context: dict, settings: Settings) -> ManagerDecision:
    new_difficulty = adjust_difficulty(context["difficulty"], context["score"], settings)

    # 5. Planned questions done
    if context["main_questions"] >= context["planned_questions"]:
        return _rule("finish", "Planned number of questions reached.", new_difficulty)

    # 6. Topic finished
    if context["topic_quota_reached"] or context["concepts_covered"]:
        reason = "Topic question quota reached." if context["topic_quota_reached"] else "All target concepts of the topic answered well."
        if context["topics_left"]:
            return _rule("next_topic", reason, context["start_difficulty"])
        return _rule("finish", reason + " No topics left.", new_difficulty)

    # 7. Continue the topic
    return _rule("next_question", f"Continue {context['topic']['name']} (score {context['score']}).", new_difficulty)


def detect_ambiguity(context: dict, settings: Settings) -> str | None:
    """Return why the situation is ambiguous, or None when rules are enough."""
    score, topic = context["score"], context["topic"]
    if not context["can_follow_up"]:
        return None  # without follow-up budget the only real options are rule-based
    if topic["importance"] in IMPORTANT and context["missing"] and settings.follow_up_threshold <= score < settings.increase_difficulty_threshold:
        return (f"The answer is partly right (score {score}) on a {topic['importance']} topic but missed "
                f"{len(context['missing'])} key point(s): a follow-up may or may not be worth the time.")
    if context["inaccuracies"] and score >= settings.follow_up_threshold:
        return "The answer passed overall but contains a technical inaccuracy that may be a misconception."
    return None


def allowed_actions(context: dict) -> list[str]:
    """Actions the LLM may choose from (the rules' limits still apply)."""
    actions = ["follow_up"] if context["can_follow_up"] else []
    if context["main_questions"] >= context["planned_questions"]:
        return actions + ["finish"]
    if not context["topic_quota_reached"]:
        actions.append("next_question")
    actions.append("next_topic" if context["topics_left"] else "finish")
    return actions


def _ask_llm(context: dict, ambiguity: str, settings: Settings) -> ManagerDecision | None:
    allowed = allowed_actions(context)
    messages = [
        SystemMessage(content=MANAGER_SYSTEM_PROMPT),
        HumanMessage(content=MANAGER_USER_PROMPT.format(
            ambiguity=ambiguity,
            topic=context["topic"]["name"],
            importance=context["topic"]["importance"],
            difficulty=context["difficulty"],
            question=context["last"]["question"]["text"],
            score=context["score"],
            coverage=context["last"]["evaluation"].get("key_point_coverage", "n/a"),
            missing="; ".join(context["missing"]) or "none",
            inaccuracies="; ".join(context["inaccuracies"]) or "none",
            answered=len(context["history"]),
            main_questions=context["main_questions"],
            planned_questions=context["planned_questions"],
            topic_questions=context["topic_main_count"],
            topic_quota=context["topic"]["question_quota"],
            follow_ups_used=context["follow_ups_total"],
            follow_up_budget=settings.max_extra_follow_ups_per_interview,
            minutes_left=round(context["seconds_left"] / 60, 1),
            duration=context["duration_minutes"],
            topic_scores=", ".join(f"{item['topic']} {item['average_score']}" for item in context["topic_scores"]) or "none yet",
            allowed_actions=", ".join(allowed),
        )),
    ]
    try:
        result = llm_service.generate_structured(messages, ManagerLLMDecision, agent_name="manager")
    except llm_service.AllProvidersFailedError as error:
        logger.warning("manager LLM unavailable, using rules: %s", error)
        return None

    # Validate against the rules: the LLM cannot pick an action the limits do not allow.
    if result.action not in allowed:
        logger.warning("manager LLM chose disallowed action %s (allowed %s), using rules", result.action, allowed)
        return None
    focus = None
    if result.action == "follow_up":
        candidates = context["missing"] + context["inaccuracies"]
        focus = next((item for item in candidates if item.strip().lower() == result.focus_concept.strip().lower()), None)
        focus = focus or (context["missing"][0] if context["missing"] else (context["inaccuracies"][0] if context["inaccuracies"] else None))
    difficulty = (
        context["start_difficulty"] if result.action == "next_topic"
        else _shift_difficulty(context["difficulty"], result.difficulty_change)
    )
    return ManagerDecision(action=result.action, reason=result.reason, next_difficulty=difficulty,
                           focus_concept=focus, decided_by="llm")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_context(state: dict, settings: Settings, now: float) -> dict:
    """Collect every number the rules and the LLM prompt need, in one place."""
    history = state["qa_history"]
    last = history[-1]
    topics = state["plan"]["topics"]
    topic = topics[state["current_topic_index"]]
    main_questions = [record for record in history if not record["question"]["is_follow_up"]]
    topic_main = [record for record in main_questions if record["question"]["topic"] == topic["name"]]
    elapsed = now - state["started_at"]
    completed = set(state.get("completed_topics", [])) | {topic["name"]}
    follow_ups_total = len(history) - len(main_questions)
    return {
        "history": history,
        "last": last,
        "score": last["evaluation"]["overall_score"],
        "missing": last["evaluation"]["missing_concepts"],
        "inaccuracies": last["evaluation"].get("inaccuracies", []),
        "topic": topic,
        "topic_index": state["current_topic_index"],
        "difficulty": state["current_difficulty"],
        "start_difficulty": state["start_difficulty"],
        "duration_minutes": state["duration_minutes"],
        "seconds_left": state["duration_minutes"] * 60 - elapsed,
        # average time per answered question; needs 2+ answers to be meaningful
        "avg_turn_seconds": elapsed / len(history) if len(history) >= 2 else None,
        "main_questions": len(main_questions),
        "planned_questions": state["plan"]["total_questions"],
        "topic_main_count": len(topic_main),
        "topic_quota_reached": len(topic_main) >= topic["question_quota"],
        "concepts_covered": _all_target_concepts_answered_well(topic, topic_main, settings),
        "topics_left": any(item["name"] not in completed for item in topics),
        "follow_ups_total": follow_ups_total,
        "can_follow_up": (
            _trailing_follow_ups(history) < settings.max_follow_ups_per_question
            and follow_ups_total < settings.max_extra_follow_ups_per_interview
        ),
        "topic_scores": topic_scores(history, topics),
    }


def next_topic_index(topics: list[dict], completed: list[str]) -> int:
    """The most important topic not completed yet (plan order breaks ties)."""
    remaining = [(index, topic) for index, topic in enumerate(topics) if topic["name"] not in completed]
    if not remaining:
        return len(topics) - 1
    return max(remaining, key=lambda pair: (IMPORTANCE_WEIGHTS[pair[1]["importance"]], -pair[0]))[0]


def adjust_difficulty(current: str, score: float, settings: Settings) -> str:
    """Move one level up after a strong answer, one level down after a weak one."""
    if score >= settings.increase_difficulty_threshold:
        return _shift_difficulty(current, +1)
    if score < settings.follow_up_threshold:
        return _shift_difficulty(current, -1)
    return current


def _shift_difficulty(current: str, change: int) -> str:
    index = max(0, min(len(DIFFICULTY_LEVELS) - 1, DIFFICULTY_LEVELS.index(current) + change))
    return DIFFICULTY_LEVELS[index]


def _rule(action: str, reason: str, difficulty: str, focus: str | None = None) -> ManagerDecision:
    return ManagerDecision(action=action, reason=reason, next_difficulty=difficulty, focus_concept=focus, decided_by="rule")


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
