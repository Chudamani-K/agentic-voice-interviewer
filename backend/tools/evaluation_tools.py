"""Deterministic scoring functions used by the Evaluator, Manager and Report agents.

Numbers are computed in Python, never by the LLM, so the same evaluations
always produce the same scores.
"""

# Weight of each rubric dimension in the overall answer score (sums to 1.0).
# Correctness matters most; clarity matters least (and transcription noise
# must not be punished, see the evaluator prompt).
DIMENSION_WEIGHTS = {
    "correctness": 0.40,
    "technical_depth": 0.25,
    "relevance": 0.20,
    "communication_clarity": 0.15,
}

IMPORTANCE_WEIGHTS = {"critical": 4, "high": 3, "medium": 2, "low": 1}


def overall_answer_score(dimension_scores: dict[str, int]) -> float:
    """Weighted average of the four 0-10 rubric scores, rounded to 1 decimal."""
    total = sum(dimension_scores[name] * weight for name, weight in DIMENSION_WEIGHTS.items())
    return round(total, 1)


def missing_key_points(expected_key_points: list[str], missing_numbers: list[int]) -> list[str]:
    """Map the evaluator's 1-based key point numbers back to the key point text.

    Numbers outside the valid range are ignored, so the LLM cannot invent
    missing concepts that were never expected.
    """
    missing = []
    for number in sorted(set(missing_numbers)):
        if 1 <= number <= len(expected_key_points):
            missing.append(expected_key_points[number - 1])
    return missing


def topic_scores(qa_history: list[dict], plan_topics: list[dict]) -> list[dict]:
    """Average answer score per planned topic (topics with no answers are skipped)."""
    results = []
    for topic in plan_topics:
        scores = [
            record["evaluation"]["overall_score"]
            for record in qa_history
            if record["question"]["topic"] == topic["name"]
        ]
        if scores:
            results.append(
                {
                    "topic": topic["name"],
                    "importance": topic["importance"],
                    "average_score": round(sum(scores) / len(scores), 1),
                    "questions_answered": len(scores),
                }
            )
    return results


def overall_interview_score(per_topic: list[dict]) -> float:
    """Importance-weighted average of topic scores (critical topics count most)."""
    if not per_topic:
        return 0.0
    weights = [IMPORTANCE_WEIGHTS[item["importance"]] for item in per_topic]
    total = sum(item["average_score"] * weight for item, weight in zip(per_topic, weights))
    return round(total / sum(weights), 1)
