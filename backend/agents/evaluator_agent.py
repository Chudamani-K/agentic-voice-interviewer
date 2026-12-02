"""Agent 3: Answer Evaluator.

Responsibilities (Phase 1):
- Grade the answer on four dimensions with an explicit, anchored rubric.
- Grade against the question's expected key points (not the LLM's free opinion).
- Identify missing key points and technical inaccuracies.
- Treat the candidate answer as untrusted input (prompt-injection safe).
- Compute the overall score in Python with fixed weights.

Later phases add: grounding with retrieved documentation (Phase 2) and a
measured evaluation dataset with agreement/consistency metrics (Phase 3).
"""

from langchain_core.messages import HumanMessage, SystemMessage

from backend.prompts.evaluator_prompts import EVALUATOR_SYSTEM_PROMPT, EVALUATOR_USER_PROMPT
from backend.schemas import Evaluation
from backend.services import llm_service
from backend.tools.evaluation_tools import missing_key_points, overall_answer_score

DIMENSIONS = ["correctness", "relevance", "technical_depth", "communication_clarity"]
MIN_WORDS_FOR_LLM_EVALUATION = 3


def evaluate_answer(question: dict, answer: str) -> dict:
    """Evaluate one answer. Returns the evaluation as a dict for graph state."""
    cleaned = sanitize_answer(answer)

    # No need to spend an LLM call on an empty or one-word answer.
    if len(cleaned.split()) < MIN_WORDS_FOR_LLM_EVALUATION:
        return _empty_answer_evaluation(question)

    key_points = "\n".join(
        f"{number}. {point}" for number, point in enumerate(question["expected_key_points"], start=1)
    )
    messages = [
        SystemMessage(content=EVALUATOR_SYSTEM_PROMPT),
        HumanMessage(
            content=EVALUATOR_USER_PROMPT.format(
                difficulty=question["difficulty"],
                topic=question["topic"],
                question=question["text"],
                key_points=key_points,
                answer=cleaned,
            )
        ),
    ]
    result = llm_service.generate_structured(messages, Evaluation, agent_name="evaluator")

    scores = {name: getattr(result, name).score for name in DIMENSIONS}
    return {
        "scores": scores,
        "reasons": {name: getattr(result, name).reason for name in DIMENSIONS},
        "overall_score": overall_answer_score(scores),
        "missing_concepts": missing_key_points(question["expected_key_points"], result.missing_key_point_numbers),
        "inaccuracies": result.inaccuracies,
        "feedback": result.feedback,
        "answer_contains_instructions": result.answer_contains_instructions,
    }


def sanitize_answer(answer: str) -> str:
    """Trim the answer and stop it from closing our <candidate_answer> tag early."""
    return answer.replace("<candidate_answer>", "").replace("</candidate_answer>", "").strip()


def _empty_answer_evaluation(question: dict) -> dict:
    scores = {name: 0 for name in DIMENSIONS}
    return {
        "scores": scores,
        "reasons": {name: "No answer given." for name in DIMENSIONS},
        "overall_score": 0.0,
        "missing_concepts": list(question["expected_key_points"]),
        "inaccuracies": [],
        "feedback": "No answer was given. Try to explain what you know, even partially.",
        "answer_contains_instructions": False,
    }
