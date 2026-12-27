"""Agent 5: Report Generator.

Responsibilities:
- Python computes all numbers: per-topic scores and the importance-weighted
  overall score, and collects every missing key point from the evaluations.
- The LLM writes the narrative (strengths, weaknesses, communication feedback,
  learning recommendations) from those numbers and the interview record, so it
  cannot invent or change scores.

- Compare topic scores with the candidate's previous interview (long-term memory,
  computed in Python) and let the narrative mention the progress.
The report is then saved to PostgreSQL by the graph node.
"""

from langchain_core.messages import HumanMessage, SystemMessage

from backend.agents.evaluator_agent import sanitize_answer
from backend.prompts.report_prompts import REPORT_SYSTEM_PROMPT, REPORT_USER_PROMPT
from backend.schemas import InterviewReport, ReportNarrative
from backend.services import llm_service
from backend.tools import memory_tools
from backend.tools.evaluation_tools import overall_interview_score, topic_scores

MAX_ANSWER_CHARS_IN_PROMPT = 600  # keeps the prompt small for free-tier token limits


def generate_report(qa_history: list[dict], plan: dict, history: dict | None = None) -> dict:
    """Build the final report. Returns it as a dict for graph state.

    history: the candidate's long-term memory loaded at the start of the interview.
    """
    history = history or {}
    per_topic = topic_scores(qa_history, plan["topics"])
    overall = overall_interview_score(per_topic)
    missing = _unique_missing_concepts(qa_history)
    changes = memory_tools.compare_with_previous(per_topic, history.get("topic_scores", {}))
    comparison = memory_tools.describe_changes(changes)

    if not qa_history:
        # Nothing to analyse (e.g. time ran out before any answer): no LLM call needed.
        narrative = ReportNarrative(
            strengths=[], weaknesses=[], communication_feedback="No answers were recorded.",
            recommended_learning_topics=[], summary="The interview ended before any question was answered.",
        )
    else:
        messages = [
            SystemMessage(content=REPORT_SYSTEM_PROMPT),
            HumanMessage(
                content=REPORT_USER_PROMPT.format(
                    overall_score=overall,
                    topic_scores="\n".join(
                        f"- {item['topic']} ({item['importance']}): {item['average_score']}/10 "
                        f"over {item['questions_answered']} question(s)"
                        for item in per_topic
                    ),
                    missing_concepts="\n".join(f"- {point}" for point in missing) or "(none)",
                    comparison=comparison or "No previous interview on these topics.",
                    record=_format_record(qa_history),
                )
            ),
        ]
        narrative = llm_service.generate_structured(messages, ReportNarrative, agent_name="report")

    report = InterviewReport(
        overall_score=overall,
        topic_scores=per_topic,
        missing_concepts=missing,
        previous_comparison=comparison,
        score_changes=changes,
        **narrative.model_dump(),
    )
    return report.model_dump()


def _unique_missing_concepts(qa_history: list[dict]) -> list[str]:
    seen, result = set(), []
    for record in qa_history:
        for point in record["evaluation"]["missing_concepts"]:
            if point.lower() not in seen:
                seen.add(point.lower())
                result.append(point)
    return result


def _format_record(qa_history: list[dict]) -> str:
    lines = []
    for number, record in enumerate(qa_history, start=1):
        question = record["question"]
        evaluation = record["evaluation"]
        kind = "follow-up" if question["is_follow_up"] else "question"
        lines.append(
            f"{number}. [{question['topic']} / {question['concept']} / {kind}] {question['text']}\n"
            f"   Answer (untrusted text): {sanitize_answer(record['answer'])[:MAX_ANSWER_CHARS_IN_PROMPT]}\n"
            f"   Score: {evaluation['overall_score']}/10. Evaluator feedback: {evaluation['feedback']}"
        )
    return "\n".join(lines)
