"""Agent 3: Answer Evaluator.

Responsibilities:
- Grade the answer on four dimensions with an explicit, anchored rubric
  (evaluation_tools.RUBRIC), not an open-ended "rate this answer".
- Grade against the question's expected key points.
- Check correctness against official documentation: the SAME doc sections that
  were used to write the question (stored with it), or a fresh retrieval if the
  question has none (Phase 2/3 grounding).
- Identify missing key points and technical inaccuracies.
- Treat the candidate answer as untrusted input (prompt-injection safe).
- Compute the overall score in Python: fixed dimension weights, scaled by the
  share of expected key points the answer covered.

Its quality is measured, not assumed: see evaluation/evaluate_system.py evaluator.
"""

from langchain_core.messages import HumanMessage, SystemMessage

from backend.prompts.evaluator_prompts import EVALUATOR_SYSTEM_PROMPT, EVALUATOR_USER_PROMPT
from backend.schemas import Evaluation
from backend.services import llm_service
from backend.tools import knowledge_tools
from backend.tools.evaluation_tools import (
    evaluation_criteria,
    expected_concepts,
    key_point_coverage,
    missing_key_points,
    overall_answer_score,
)

DIMENSIONS = ["correctness", "relevance", "technical_depth", "communication_clarity"]
MIN_WORDS_FOR_LLM_EVALUATION = 3


def evaluate_answer(question: dict, answer: str) -> dict:
    """Evaluate one answer. Returns the evaluation as a dict for graph state."""
    cleaned = sanitize_answer(answer)

    # No need to spend an LLM call on an empty or one-word answer.
    if len(cleaned.split()) < MIN_WORDS_FOR_LLM_EVALUATION:
        return _empty_answer_evaluation(question)

    messages = [
        SystemMessage(content=EVALUATOR_SYSTEM_PROMPT.format(rubric=evaluation_criteria())),
        HumanMessage(
            content=EVALUATOR_USER_PROMPT.format(
                difficulty=question["difficulty"],
                topic=question["topic"],
                question=question["text"],
                key_points=expected_concepts(question),
                documentation=evaluation_context(question),
                answer=cleaned,
            )
        ),
    ]
    result = llm_service.generate_structured(messages, Evaluation, agent_name="evaluator")

    scores = {name: getattr(result, name).score for name in DIMENSIONS}
    total_points = len(question["expected_key_points"])
    coverage = key_point_coverage(total_points, result.missing_key_point_numbers)
    return {
        "scores": scores,
        "reasons": {name: getattr(result, name).reason for name in DIMENSIONS},
        "key_point_coverage": round(coverage, 2),
        "overall_score": overall_answer_score(scores, coverage),
        "missing_key_point_numbers": sorted(n for n in set(result.missing_key_point_numbers) if 1 <= n <= total_points),
        "missing_concepts": missing_key_points(question["expected_key_points"], result.missing_key_point_numbers),
        "inaccuracies": result.inaccuracies,
        "feedback": result.feedback,
        "answer_contains_instructions": result.answer_contains_instructions,
    }


def evaluation_context(question: dict) -> str:
    """Documentation used to check correctness.

    Prefer the context the question was generated from (consistent grading, no
    extra retrieval); otherwise retrieve it for the question's concept.
    """
    if question.get("reference_context"):
        return question["reference_context"]
    docs = knowledge_tools.search_documentation(
        f"{question.get('concept', '')}: {question['text']}", topic=question["topic"]
    )
    return knowledge_tools.format_documentation_context(docs)


def sanitize_answer(answer: str) -> str:
    """Trim the answer and stop it from closing our <candidate_answer> tag early."""
    return answer.replace("<candidate_answer>", "").replace("</candidate_answer>", "").strip()


def _empty_answer_evaluation(question: dict) -> dict:
    scores = {name: 0 for name in DIMENSIONS}
    return {
        "scores": scores,
        "reasons": {name: "No answer given." for name in DIMENSIONS},
        "key_point_coverage": 0.0,
        "overall_score": 0.0,
        "missing_key_point_numbers": list(range(1, len(question["expected_key_points"]) + 1)),
        "missing_concepts": list(question["expected_key_points"]),
        "inaccuracies": [],
        "feedback": "No answer was given. Try to explain what you know, even partially.",
        "answer_contains_instructions": False,
    }
