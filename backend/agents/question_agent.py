"""Agent 2: Question Generator.

Responsibilities:
- Pick WHICH concept to ask about next: the next untested target concept of the
  current topic from the plan, then untested concepts from the YAML catalogue,
  or the gap found by the Manager for a follow-up.
- Retrieve official documentation for that concept from ChromaDB (topic-filtered)
  and use it to ground the question and its expected key points (Phase 2).
- Generate the question at the difficulty chosen by the Manager.
- Produce expected key points, which the Evaluator later grades against, and keep
  the documentation sources with the question.
- Avoid repeating questions already asked in this interview.

Phase 5 adds embedding-based duplicate detection across interviews.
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
from backend.tools import knowledge_tools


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
        docs = knowledge_tools.search_documentation(f"{topic['name']}: {concept}", topic=topic["name"])
        user_prompt = FOLLOW_UP_QUESTION_PROMPT.format(
            topic=topic["name"],
            previous_question=last["question"]["text"],
            previous_answer=last["answer"],
            missing_points="; ".join(last["evaluation"]["missing_concepts"]) or "none listed",
            focus_concept=concept,
            difficulty=difficulty,
            previous_questions=previous_questions,
            documentation=knowledge_tools.format_documentation_context(docs),
        )
    else:
        concept = choose_next_concept(topic, history)
        search_query = f"{topic['name']}: {concept}" if concept else topic["name"]
        docs = knowledge_tools.search_documentation(search_query, topic=topic["name"])
        user_prompt = MAIN_QUESTION_PROMPT.format(
            topic=topic["name"],
            concept=concept or f"any other important {topic['name']} concept not asked yet",
            difficulty=difficulty,
            previous_questions=previous_questions,
            documentation=knowledge_tools.format_documentation_context(docs),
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
        "sources": knowledge_tools.source_references(docs),
        # The Evaluator checks the answer against the same documentation.
        "reference_context": knowledge_tools.format_documentation_context(docs) if docs else None,
    }


def choose_next_concept(topic: dict, history: list[dict]) -> str | None:
    """Return the next concept of this topic that has not been asked yet.

    Order: the planner's target concepts first, then other concepts from the
    catalogue. Returns None only when everything was covered; the LLM then
    picks another important concept of the topic.
    """
    asked = {
        record["question"]["concept"].strip().lower()
        for record in history
        if record["question"]["topic"] == topic["name"]
    }
    candidates = list(topic["target_concepts"]) + knowledge_tools.get_topic_concepts(topic["name"])
    for concept in candidates:
        if concept.strip().lower() not in asked:
            return concept
    return None


def _format_previous_questions(history: list[dict]) -> str:
    if not history:
        return "(none yet)"
    return "\n".join(f"- {record['question']['text']}" for record in history)
