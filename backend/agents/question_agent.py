"""Agent 2: Question Generator.

Responsibilities (Phase 1):
- Pick WHICH concept to ask about next: the next untested target concept of the
  current topic from the plan, or the gap found by the Manager for a follow-up.
- Generate the question at the difficulty chosen by the Manager.
- Produce expected key points, which the Evaluator later grades against.
- Avoid repeating questions already asked in this interview.

Later phases add: documentation retrieval from ChromaDB (Phase 2) and
embedding-based duplicate detection across interviews (Phase 5).
"""

import uuid

from langchain_core.messages import HumanMessage, SystemMessage

from backend.prompts.question_prompts import (
    FOLLOW_UP_QUESTION_PROMPT,
    MAIN_QUESTION_PROMPT,
    QUESTION_SYSTEM_PROMPT,
)
from backend.schemas import GeneratedQuestion
from backend.services import llm_service


def generate_question(state: dict) -> dict:
    """Create the next question. Returns the question as a dict for graph state."""
    topic = state["plan"]["topics"][state["current_topic_index"]]
    difficulty = state["current_difficulty"]
    history = state.get("qa_history", [])
    decision = state.get("last_decision") or {}
    previous_questions = _format_previous_questions(history)

    is_follow_up = decision.get("action") == "follow_up" and bool(history)
    if is_follow_up:
        last = history[-1]
        concept = decision.get("focus_concept") or last["question"]["concept"]
        user_prompt = FOLLOW_UP_QUESTION_PROMPT.format(
            topic=topic["name"],
            previous_question=last["question"]["text"],
            previous_answer=last["answer"],
            missing_points="; ".join(last["evaluation"]["missing_concepts"]) or "none listed",
            focus_concept=concept,
            difficulty=difficulty,
            previous_questions=previous_questions,
        )
    else:
        concept = choose_next_concept(topic, history)
        user_prompt = MAIN_QUESTION_PROMPT.format(
            topic=topic["name"],
            concept=concept or f"any other important {topic['name']} concept not asked yet",
            difficulty=difficulty,
            previous_questions=previous_questions,
        )

    messages = [SystemMessage(content=QUESTION_SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
    generated = llm_service.generate_structured(messages, GeneratedQuestion, agent_name="question_generator")

    return {
        "question_id": str(uuid.uuid4()),
        "text": generated.question.strip(),
        "topic": topic["name"],
        "importance": topic["importance"],
        # Keep the concept WE chose (not the LLM's wording) so coverage tracking stays exact.
        "concept": concept or generated.concept,
        "question_type": generated.question_type,
        "difficulty": difficulty,
        "expected_key_points": generated.expected_key_points,
        "is_follow_up": is_follow_up,
    }


def choose_next_concept(topic: dict, history: list[dict]) -> str | None:
    """Return the first planned concept of this topic that has not been asked yet.

    Returns None when all planned concepts were covered; the LLM then picks
    another important concept of the topic.
    """
    asked = {
        record["question"]["concept"].strip().lower()
        for record in history
        if record["question"]["topic"] == topic["name"]
    }
    for concept in topic["target_concepts"]:
        if concept.strip().lower() not in asked:
            return concept
    return None


def _format_previous_questions(history: list[dict]) -> str:
    if not history:
        return "(none yet)"
    return "\n".join(f"- {record['question']['text']}" for record in history)
