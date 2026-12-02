"""Deterministic scoring functions used by the Evaluator, Manager and Report agents.

Numbers are computed in Python, never by the LLM, so the same evaluations
always produce the same scores.
"""

# The evaluation rubric: what each dimension measures and anchored score bands.
# Single source of truth for the evaluator prompt, tests and README.
RUBRIC = {
    "correctness": {
        "measures": "Are the technical statements true?",
        "bands": [
            (9, 10, "all statements correct, no errors"),
            (6, 8, "mostly correct, minor imprecision"),
            (3, 5, "mix of correct and incorrect statements"),
            (0, 2, "mostly wrong, or no technical content"),
        ],
    },
    "relevance": {
        "measures": "Does it answer the question that was asked?",
        "bands": [
            (9, 10, "directly answers the question"),
            (6, 8, "answers it but drifts partly off-topic"),
            (3, 5, "only partly addresses the question"),
            (0, 2, "does not address the question"),
        ],
    },
    "technical_depth": {
        "measures": "How many expected key points are covered, and how deeply?",
        "bands": [
            (9, 10, "covers nearly all key points with reasons, trade-offs or examples"),
            (6, 8, "covers most key points with some explanation"),
            (3, 5, "covers a few key points superficially"),
            (0, 2, "covers almost none"),
        ],
    },
    "communication_clarity": {
        "measures": "Is the explanation logically organised and understandable? (NOT grammar or accent)",
        "bands": [
            (9, 10, "clear structure, easy to follow"),
            (6, 8, "understandable with some jumps"),
            (3, 5, "hard to follow in places: vague, rambling or disorganised"),
            (0, 2, "incoherent, or no real explanation"),
        ],
    },
}


def evaluation_criteria() -> str:
    """The rubric formatted for the evaluator prompt."""
    lines = []
    for dimension, rule in RUBRIC.items():
        lines.append(f"{dimension} - {rule['measures']}")
        lines += [f"  {low}-{high}: {text}" for low, high, text in rule["bands"]]
    return "\n".join(lines)


def expected_concepts(question: dict) -> str:
    """The question's expected key points as a numbered list (numbers are used by the evaluator)."""
    return "\n".join(f"{number}. {point}" for number, point in enumerate(question["expected_key_points"], start=1))


# Weight of each rubric dimension in the overall answer score (sums to 1.0).
# Correctness and depth matter most; clarity matters least (and transcription
# noise must not be punished, see the evaluator prompt).
DIMENSION_WEIGHTS = {
    "correctness": 0.35,
    "technical_depth": 0.35,
    "relevance": 0.15,
    "communication_clarity": 0.15,
}

# Key point coverage scales the overall score between this floor and 1.0.
# Why: the first evaluator measurement showed that correct-but-incomplete answers
# (e.g. 2 of 5 key points) still scored ~8/10, because correctness and relevance
# stay high. Coverage is computed in Python from the missing key points, which the
# evaluator identifies reliably (precision 0.94, recall 0.98 in that measurement).
COVERAGE_FLOOR = 0.5

IMPORTANCE_WEIGHTS = {"critical": 4, "high": 3, "medium": 2, "low": 1}


def key_point_coverage(total_key_points: int, missing_numbers: list[int]) -> float:
    """Share of expected key points the answer covered (0.0 - 1.0)."""
    if total_key_points == 0:
        return 1.0
    missing = {n for n in missing_numbers if 1 <= n <= total_key_points}
    return (total_key_points - len(missing)) / total_key_points


def overall_answer_score(dimension_scores: dict[str, int], coverage: float = 1.0) -> float:
    """Weighted average of the four 0-10 rubric scores, scaled by key point coverage.

    coverage 1.0 keeps the weighted score; coverage 0.0 halves it (COVERAGE_FLOOR).
    """
    weighted = sum(dimension_scores[name] * weight for name, weight in DIMENSION_WEIGHTS.items())
    return round(weighted * (COVERAGE_FLOOR + (1 - COVERAGE_FLOOR) * coverage), 1)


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
