"""Agent 1: Interview Planner.

Responsibilities (Phase 1, topic mode):
- LLM: decide each topic's importance and the concepts worth examining.
- Python: check the LLM's plan against what the candidate actually selected,
  then allocate the question budget across topics by importance and duration.

The split is deliberate: judging what matters is a reasoning task (LLM),
dividing N questions fairly is arithmetic (Python, deterministic and testable).

Since Phase 2 the planner sees the YAML concept catalogue for each topic.
Later phases add: resume/JD analysis (Phase 6), candidate history and weak
concepts (Phase 5).
"""

from langchain_core.messages import HumanMessage, SystemMessage

from backend.prompts.planner_prompts import PLANNER_SYSTEM_PROMPT, PLANNER_USER_PROMPT
from backend.schemas import InterviewPlan, PlannedTopic
from backend.services import llm_service
from backend.tools import knowledge_tools

# Main questions (follow-ups not included) per interview length.
# Spec targets: 15 min -> 6-8 questions, 30 min -> 10-15 questions.
QUESTION_BUDGET = {15: 7, 30: 12}

# How much interview attention each importance level gets, relative to "low".
IMPORTANCE_WEIGHTS = {"critical": 4, "high": 3, "medium": 2, "low": 1}


def create_plan(selected_topics: list[str], difficulty: str, duration_minutes: int) -> dict:
    """Build the interview plan. Returns a plain dict to store in graph state."""
    total_questions = QUESTION_BUDGET[duration_minutes]

    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(
            content=PLANNER_USER_PROMPT.format(
                topics=", ".join(selected_topics),
                difficulty=difficulty,
                duration=duration_minutes,
                total_questions=total_questions,
                catalogue="\n".join(
                    f"- {topic}: {', '.join(knowledge_tools.get_topic_concepts(topic)) or '(none)'}"
                    for topic in selected_topics
                ),
            )
        ),
    ]
    llm_plan = llm_service.generate_structured(messages, InterviewPlan, agent_name="planner")

    topics = align_topics_with_selection(llm_plan.topics, selected_topics)
    quotas = allocate_questions(topics, total_questions)

    return {
        "strategy": llm_plan.strategy,
        "total_questions": total_questions,
        "topics": [
            {**topic.model_dump(), "question_quota": quota}
            for topic, quota in zip(topics, quotas)
        ],
    }


def align_topics_with_selection(planned: list[PlannedTopic], selected: list[str]) -> list[PlannedTopic]:
    """Keep exactly the topics the candidate selected, in their order.

    The LLM may rename, drop or invent topics. We never trust that blindly:
    unknown topics are discarded and missing ones are added with medium importance.
    """
    by_name = {topic.name.strip().lower(): topic for topic in planned}
    aligned = []
    for name in selected:
        topic = by_name.get(name.lower())
        if topic is None:
            topic = PlannedTopic(
                name=name,
                importance="medium",
                target_concepts=[name],
                rationale="Selected by the candidate; not covered by the generated plan.",
            )
        else:
            topic = topic.model_copy(update={"name": name})  # use the exact selected name
        if not topic.target_concepts:
            topic = topic.model_copy(update={"target_concepts": [name]})
        aligned.append(topic)
    return aligned


def allocate_questions(topics: list[PlannedTopic], total_questions: int) -> list[int]:
    """Split `total_questions` across topics in proportion to importance.

    Every topic gets at least one question. Remaining questions go to the topics
    with the largest fractional share (largest-remainder method), so the result
    always sums to `total_questions` (or to len(topics) if there are more topics
    than questions).
    """
    if not topics:
        return []
    total_questions = max(total_questions, len(topics))
    weights = [IMPORTANCE_WEIGHTS[topic.importance] for topic in topics]

    # 1 guaranteed question per topic, the rest shared by weight
    remaining = total_questions - len(topics)
    shares = [remaining * weight / sum(weights) for weight in weights]
    quotas = [1 + int(share) for share in shares]

    leftover = total_questions - sum(quotas)
    by_fraction = sorted(range(len(topics)), key=lambda i: shares[i] - int(shares[i]), reverse=True)
    for index in by_fraction[:leftover]:
        quotas[index] += 1
    return quotas
