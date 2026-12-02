"""Conditional routing functions for the interview graph."""

from backend.graph.state import InterviewState


def route_by_mode(state: InterviewState) -> str:
    """Conditional entry: choose the preparation step from the interview mode
    (mode selection is input routing, not an agent)."""
    if state["mode"] == "topic":
        return "prepare_topic_context"
    if state["mode"] == "resume":
        return "prepare_resume_context"
    raise ValueError(f"Unknown interview mode '{state['mode']}'")


def route_after_manager(state: InterviewState) -> str:
    """Follow the Manager's structured decision."""
    action = state["last_decision"]["action"]
    if action == "finish":
        return "report"
    # follow_up, next_question and next_topic all go to the Question Generator;
    # it reads last_decision and current_topic_index to know what to ask.
    return "question_generator"
