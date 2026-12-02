"""Builds the interview StateGraph.

START -(mode)-> prepare_topic_context | prepare_resume_context -> load_candidate_history -> planner -> question_generator
      -> present_question -> await_answer (interrupt) -> evaluator -> manager
      -(decision)-> question_generator (follow_up / next_question / next_topic)
                 -> report -> END (finish)
"""

from langgraph.graph import END, START, StateGraph

from backend.graph import edges, nodes
from backend.graph.state import InterviewState


def build_graph(checkpointer):
    builder = StateGraph(InterviewState)

    builder.add_node("prepare_topic_context", nodes.prepare_topic_context)
    builder.add_node("prepare_resume_context", nodes.prepare_resume_context)
    builder.add_node("load_candidate_history", nodes.load_candidate_history)
    builder.add_node("planner", nodes.planner_node)
    builder.add_node("question_generator", nodes.question_node)
    builder.add_node("present_question", nodes.present_question)
    builder.add_node("await_answer", nodes.await_answer)
    builder.add_node("evaluator", nodes.evaluator_node)
    builder.add_node("manager", nodes.manager_node)
    builder.add_node("report", nodes.report_node)

    builder.add_conditional_edges(START, edges.route_by_mode, ["prepare_topic_context", "prepare_resume_context"])
    builder.add_edge("prepare_topic_context", "load_candidate_history")
    builder.add_edge("prepare_resume_context", "load_candidate_history")
    builder.add_edge("load_candidate_history", "planner")
    builder.add_edge("planner", "question_generator")
    builder.add_edge("question_generator", "present_question")
    builder.add_edge("present_question", "await_answer")
    builder.add_edge("await_answer", "evaluator")
    builder.add_edge("evaluator", "manager")
    builder.add_conditional_edges("manager", edges.route_after_manager, ["question_generator", "report"])
    builder.add_edge("report", END)

    return builder.compile(checkpointer=checkpointer)
