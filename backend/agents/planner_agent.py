"""Agent 1: Interview Planner.

Responsibilities:
- Topic mode: plan the topics the candidate selected.
- Resume mode: plan the supported topics found on the resume / job description, using the
  candidate's experience, projects, the job's requirements and a rule-based gap analysis.
- LLM: decide each topic's importance and the concepts worth examining.
- Python: check the LLM's plan against what the candidate actually selected,
  then allocate the question budget across topics by importance and duration.

The split is deliberate: judging what matters is a reasoning task (LLM),
dividing N questions fairly is arithmetic (Python, deterministic and testable).

Since Phase 2 the planner sees the YAML concept catalogue for each topic.
Since Phase 5 it uses the candidate's long-term memory: the LLM sees past scores
and weak concepts, and Python re-tests weak concepts first and raises the
importance of topics scored below 5 last time.
Since Phase 6 it plans resume-based interviews: job-required topics the resume barely
shows ("gaps", found by resume_tools) always stay critical.
"""

from langchain_core.messages import HumanMessage, SystemMessage

from backend.prompts.planner_prompts import (
    PLANNER_SYSTEM_PROMPT,
    PLANNER_USER_PROMPT,
    RESUME_MODE_DESCRIPTION,
    TOPIC_MODE_DESCRIPTION,
)
from backend.schemas import InterviewPlan, PlannedTopic
from backend.services import llm_service
from backend.tools import knowledge_tools

# Main questions (follow-ups not included) per interview length.
# Spec targets: 15 min -> 6-8 questions, 30 min -> 10-15 questions.
QUESTION_BUDGET = {15: 7, 30: 12}

# How much interview attention each importance level gets, relative to "low".
IMPORTANCE_WEIGHTS = {"critical": 4, "high": 3, "medium": 2, "low": 1}


def create_plan(selected_topics: list[str], difficulty: str, duration_minutes: int, history: dict | None = None,
                resume: dict | None = None) -> dict:
    """Build the interview plan. Returns a plain dict to store in graph state.

    history: the candidate's long-term memory (memory_tools.retrieve_candidate_history).
    resume: resume mode only: {"profile", "topic_evidence", "job_description"}.
    """
    total_questions = QUESTION_BUDGET[duration_minutes]
    history = history or {}

    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(
            content=PLANNER_USER_PROMPT.format(
                mode_description=describe_resume(resume) if resume else TOPIC_MODE_DESCRIPTION,
                topics=", ".join(selected_topics),
                difficulty=difficulty,
                duration=duration_minutes,
                total_questions=total_questions,
                catalogue="\n".join(
                    f"- {topic}: {', '.join(knowledge_tools.get_topic_concepts(topic)) or '(none)'}"
                    for topic in selected_topics
                ),
                history=format_history(history),
            )
        ),
    ]
    llm_plan = llm_service.generate_structured(messages, InterviewPlan, agent_name="planner")

    topics = align_topics_with_selection(llm_plan.topics, selected_topics)
    topics = apply_history(topics, history)
    if resume:
        topics = apply_resume_gaps(topics, resume["topic_evidence"])
    quotas = allocate_questions(topics, total_questions)

    return {
        "strategy": llm_plan.strategy,
        "total_questions": total_questions,
        "topics": [
            {**topic.model_dump(), "question_quota": quota}
            for topic, quota in zip(topics, quotas)
        ],
    }


def describe_resume(resume: dict) -> str:
    profile = resume["profile"]
    projects = "\n".join(
        f"- {project['name']}: {project['summary']} (technologies: {', '.join(project['technologies'])})"
        for project in profile["projects"]
    ) or "(none listed)"
    evidence = "\n".join(
        f"- {item['topic']}: {item['importance']} ({item['reason']}; {item['resume_mentions']} resume mention(s))"
        for item in resume["topic_evidence"]
    )
    return RESUME_MODE_DESCRIPTION.format(
        years=profile["years_of_experience"],
        experience_summary=profile["experience_summary"],
        projects=projects,
        job_requirements=", ".join(profile["job_required_skills"]) or "(no job description)",
        evidence=evidence,
    )


def apply_resume_gaps(topics: list[PlannedTopic], topic_evidence: list[dict]) -> list[PlannedTopic]:
    """A topic the job requires but the resume barely shows is always critical."""
    gaps = {item["topic"] for item in topic_evidence if item["importance"] == "critical"}
    return [topic.model_copy(update={"importance": "critical"}) if topic.name in gaps else topic for topic in topics]


def format_history(history: dict) -> str:
    if not history.get("previous_interviews"):
        return "No previous interviews (first interview for this candidate)."
    lines = [f"{history['previous_interviews']} previous interview(s); last overall score {history['last_overall_score']}/10."]
    for topic, score in history.get("topic_scores", {}).items():
        lines.append(f"- {topic}: last score {score}/10")
    for topic, concepts in history.get("weak_concepts", {}).items():
        lines.append(f"- {topic} weak concepts: {', '.join(concepts)}")
    for topic, concepts in history.get("strong_concepts", {}).items():
        lines.append(f"- {topic} strong concepts: {', '.join(concepts)}")
    return "\n".join(lines)


def apply_history(topics: list[PlannedTopic], history: dict) -> list[PlannedTopic]:
    """Personalise the plan with long-term memory (deterministic, so it always happens):

    - previously weak concepts are re-tested first in their topic;
    - a topic the candidate scored below 5 on last time gets at least "high" importance,
      so it receives more questions.
    """
    weak = history.get("weak_concepts", {})
    last_scores = history.get("topic_scores", {})
    updated = []
    for topic in topics:
        concepts = list(dict.fromkeys(weak.get(topic.name, []) + topic.target_concepts))  # weak first, no duplicates
        importance = topic.importance
        if last_scores.get(topic.name, 10) < 5 and IMPORTANCE_WEIGHTS[importance] < IMPORTANCE_WEIGHTS["high"]:
            importance = "high"
        updated.append(topic.model_copy(update={"target_concepts": concepts, "importance": importance}))
    return updated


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
