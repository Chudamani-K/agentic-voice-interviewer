"""Agent 2: Question Generator.

Responsibilities:
- Pick WHICH concept to ask about next: the next untested target concept of the
  current topic from the plan, then untested concepts from the YAML catalogue,
  or the gap found by the Manager for a follow-up.
- Retrieve official documentation for that concept from ChromaDB (topic-filtered)
  and use it to ground the question and its expected key points.
- Generate the question at the difficulty chosen by the Manager.
- Produce expected key points, which the Evaluator later grades against, and keep
  the documentation sources with the question.
- Reject semantic duplicates of questions asked earlier in this interview or in the
  candidate's past interviews (embedding similarity): regenerate with an "avoid" note,
  then switch to a different concept.
- Resume mode: every other main question of a topic asks how the candidate applied the
  concept in one of their own projects.
"""

import logging
import uuid

from langchain_core.messages import HumanMessage, SystemMessage

from backend.agents.evaluator_agent import sanitize_answer
from backend.prompts.question_prompts import (
    FOLLOW_UP_QUESTION_PROMPT,
    MAIN_QUESTION_PROMPT,
    PROJECT_CONTEXT_PROMPT,
    QUESTION_SYSTEM_PROMPT,
)
from backend.schemas import GeneratedQuestion
from backend.services import llm_service
from backend.tools import knowledge_tools, question_tools, resume_tools

logger = logging.getLogger("question_agent")


MAX_GENERATION_ATTEMPTS = 3  # 1st try, retry with "avoid" note, then switch concept
MAX_PAST_QUESTIONS_IN_PROMPT = 10


def generate_question(state: dict) -> dict:
    """Create the next question. Returns the question as a dict for graph state."""
    topic = state["plan"]["topics"][state["current_topic_index"]]
    history = state.get("qa_history", [])
    decision = state.get("last_decision") or {}
    is_follow_up = decision.get("action") == "follow_up" and bool(history)
    previous = question_tools.get_previous_questions(state, topic["name"])

    if is_follow_up:
        concept = decision.get("focus_concept") or history[-1]["question"]["concept"]
    else:
        concept = choose_next_concept(topic, history)
    project = None if is_follow_up else choose_project(state, topic)

    avoid_note, rejected = "", 0
    for attempt in range(MAX_GENERATION_ATTEMPTS):
        docs = knowledge_tools.search_documentation(
            f"{topic['name']}: {concept}" if concept else topic["name"], topic=topic["name"])
        user_prompt = _build_prompt(state, topic, concept, is_follow_up, docs, previous, project) + avoid_note
        messages = [SystemMessage(content=QUESTION_SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
        generated = llm_service.generate_structured(messages, GeneratedQuestion, agent_name="question_generator")
        embedding = question_tools.embed_question(generated.question)

        duplicate = question_tools.find_duplicate(embedding, concept or generated.concept, previous)
        if duplicate is None:
            break
        rejected += 1
        logger.info("duplicate question rejected (similarity %.3f, attempt %d)", duplicate["similarity"], attempt + 1)
        avoid_note = (f"\n\nIMPORTANT: your previous draft was too similar to a question this candidate was "
                      f"already asked: \"{duplicate['text']}\". Ask about a clearly different aspect.")
        if attempt == 1 and not is_follow_up:
            # Second duplicate in a row: move to a different concept of the topic.
            other = choose_next_concept(topic, history, exclude={concept} if concept else set())
            concept = other or concept
    else:
        logger.warning("could not avoid a similar question after %d attempts; using the last one", MAX_GENERATION_ATTEMPTS)

    return {
        "question_id": str(uuid.uuid4()),
        "text": generated.question.strip(),
        "topic": topic["name"],
        "importance": topic["importance"],
        # Keep the concept WE chose (not the LLM's wording) so coverage tracking stays exact.
        "concept": concept or generated.concept,
        "question_type": generated.question_type,
        "difficulty": state["current_difficulty"],
        "expected_key_points": generated.expected_key_points,
        "is_follow_up": is_follow_up,
        "sources": knowledge_tools.source_references(docs),
        # The Evaluator checks the answer against the same documentation.
        "reference_context": knowledge_tools.format_documentation_context(docs) if docs else None,
        "embedding": embedding,  # for duplicate checks later in this interview and in future ones
        "duplicates_rejected": rejected,
        "project": project["name"] if project else None,  # resume mode: the project the question is about
    }


def choose_project(state: dict, topic: dict) -> dict | None:
    """Resume mode: every other main question of a topic (1st, 3rd, ...) is about one of the
    candidate's own projects that used the topic's technologies (rotating through them)."""
    resume = state.get("resume")
    if not resume:
        return None
    projects = resume_tools.projects_for_topic(resume["profile"], topic["name"])
    asked = sum(1 for record in state.get("qa_history", [])
                if record["question"]["topic"] == topic["name"] and not record["question"]["is_follow_up"])
    if not projects or asked % 2 == 1:
        return None
    return projects[(asked // 2) % len(projects)]


def _build_prompt(state: dict, topic: dict, concept: str | None, is_follow_up: bool, docs: list[dict],
                  previous: list[dict], project: dict | None = None) -> str:
    history = state.get("qa_history", [])
    asked = [item["text"] for item in previous]
    previous_questions = "\n".join(f"- {text}" for text in asked[: len(history) + MAX_PAST_QUESTIONS_IN_PROMPT]) or "(none yet)"
    documentation = knowledge_tools.format_documentation_context(docs)
    if is_follow_up:
        last = history[-1]
        return FOLLOW_UP_QUESTION_PROMPT.format(
            topic=topic["name"],
            previous_question=last["question"]["text"],
            previous_answer=sanitize_answer(last["answer"]),
            missing_points="; ".join(last["evaluation"]["missing_concepts"]) or "none listed",
            focus_concept=concept,
            difficulty=state["current_difficulty"],
            previous_questions=previous_questions,
            documentation=documentation,
        )
    prompt = MAIN_QUESTION_PROMPT.format(
        topic=topic["name"],
        concept=concept or f"any other important {topic['name']} concept not asked yet",
        difficulty=state["current_difficulty"],
        previous_questions=previous_questions,
        documentation=documentation,
    )
    if project:
        prompt += PROJECT_CONTEXT_PROMPT.format(name=project["name"], summary=project["summary"],
                                                technologies=", ".join(project["technologies"]))
    return prompt


def choose_next_concept(topic: dict, history: list[dict], exclude: set[str] = frozenset()) -> str | None:
    """Return the next concept of this topic that has not been asked yet.

    Order: the planner's target concepts first, then other concepts from the
    catalogue. Returns None only when everything was covered; the LLM then
    picks another important concept of the topic.
    """
    asked = {
        record["question"]["concept"].strip().lower()
        for record in history
        if record["question"]["topic"] == topic["name"]
    } | {concept.strip().lower() for concept in exclude}
    candidates = list(topic["target_concepts"]) + knowledge_tools.get_topic_concepts(topic["name"])
    for concept in candidates:
        if concept.strip().lower() not in asked:
            return concept
    return None
