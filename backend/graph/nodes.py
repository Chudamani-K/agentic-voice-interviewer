"""LangGraph nodes.

Each node is a small function: read state -> call an agent (or do a simple step)
-> return only the keys it changes. All interview reasoning lives in the agents.

Why question generation and interrupt() are in SEPARATE nodes:
when the graph resumes, LangGraph re-runs the interrupted node from its first
line. If the question were generated in the same node as interrupt(), every
resume would call the LLM again and create a different question. Keeping
`await_answer` free of side effects makes re-running it harmless.
"""

import logging
import time

from langgraph.types import interrupt

from backend.agents import evaluator_agent, manager_agent, planner_agent, question_agent, report_agent
from backend.config import AVAILABLE_TOPICS, get_settings
from backend.graph.state import InterviewState
from backend.services import metrics
from backend.tools import memory_tools, question_tools

logger = logging.getLogger("graph")


def timed(node_function):
    """Log how long each node takes (agent/node latency)."""

    def wrapper(state):
        started = time.perf_counter()
        result = node_function(state)
        duration_ms = (time.perf_counter() - started) * 1000
        metrics.record("node", node_function.__name__, duration_ms)
        logger.info("node=%s duration_ms=%d", node_function.__name__, duration_ms)
        return result

    wrapper.__name__ = node_function.__name__
    return wrapper


@timed
def prepare_topic_context(state: InterviewState) -> dict:
    """Topic mode: validate the selected topics and initialise progress fields."""
    unknown = [topic for topic in state["selected_topics"] if topic not in AVAILABLE_TOPICS]
    if unknown or not state["selected_topics"]:
        raise ValueError(f"Unsupported or missing topics: {unknown or 'none selected'}")
    return _initial_progress(state)


@timed
def prepare_resume_context(state: InterviewState) -> dict:
    """Resume mode: the API already parsed the resume and chose the topics from it
    (resume_tools); check that the profile and at least one supported topic are present."""
    if not state.get("resume") or not state["selected_topics"]:
        raise ValueError("Resume mode needs a parsed resume with at least one supported topic")
    return _initial_progress(state)


def _initial_progress(state: InterviewState) -> dict:
    return {
        "current_topic_index": 0,
        "current_difficulty": state["start_difficulty"],
        "completed_topics": [],
        "llm_manager_calls": 0,
        "current_question": None,
        "last_decision": None,
        "last_answer": None,
        "report": None,
    }


@timed
def load_candidate_history(state: InterviewState) -> dict:
    """Long-term memory: register the interview and load the candidate's past performance."""
    memory_tools.start_interview_record(state)
    history = memory_tools.retrieve_candidate_history(state["candidate_id"], state["selected_topics"], state["thread_id"])
    return {"candidate_history": history}


@timed
def planner_node(state: InterviewState) -> dict:
    plan = planner_agent.create_plan(state["selected_topics"], state["start_difficulty"], state["duration_minutes"],
                                     history=state.get("candidate_history"), resume=state.get("resume"))
    # The interview clock starts once the plan is ready, i.e. just before the first question.
    # Start with the most important topic.
    return {
        "plan": plan,
        "started_at": time.time(),
        "current_topic_index": manager_agent.next_topic_index(plan["topics"], completed=[]),
    }


@timed
def question_node(state: InterviewState) -> dict:
    return {"current_question": question_agent.generate_question(state)}


@timed
def present_question(state: InterviewState) -> dict:
    """Mark the question as asked and save it to long-term memory (with its embedding,
    for duplicate detection in future interviews). The save is idempotent."""
    question = dict(state["current_question"])
    question["asked_at"] = time.time()
    question_tools.save_question(state, question)
    return {"current_question": question}


def await_answer(state: InterviewState) -> dict:
    """Pause the graph until the API resumes it with the candidate's answer.

    interrupt() saves the state (checkpointer) and stops here. The API later calls
    graph.invoke(Command(resume={...}), config) and interrupt() returns that value.
    """
    question = state["current_question"]
    answer = interrupt(
        {
            "question_id": question["question_id"],
            "text": question["text"],
            "topic": question["topic"],
        }
    )
    return {"last_answer": answer}


@timed
def evaluator_node(state: InterviewState) -> dict:
    question = state["current_question"]
    answer = state["last_answer"]
    evaluation = evaluator_agent.evaluate_answer(question, answer["answer"])
    record = {
        "question": question,
        "answer": answer["answer"],
        "input_type": answer.get("input_type", "text"),
        "evaluation": evaluation,
    }
    memory_tools.save_answer(state, record)
    # qa_history uses operator.add, so returning a one-item list appends it.
    return {"qa_history": [record], "current_question": None}


@timed
def manager_node(state: InterviewState) -> dict:
    return manager_agent.decide_next_step(state, get_settings())


@timed
def report_node(state: InterviewState) -> dict:
    report = report_agent.generate_report(state.get("qa_history", []), state["plan"], state.get("candidate_history"))
    memory_tools.update_candidate_performance(state["thread_id"], state["candidate_id"], report)
    return {"report": report}
