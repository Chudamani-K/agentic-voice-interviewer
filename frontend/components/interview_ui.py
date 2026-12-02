"""Interview views shared by the topic and resume interview pages (typed answers).

Streamlit re-runs the page script after every interaction. To avoid duplicate
requests, backend calls happen only inside button callbacks (on_click), and the
latest interview status is kept in st.session_state[key]. The backend also rejects
an answer for a question that is no longer pending (HTTP 409).

`key` keeps each page's interview separate in the shared session state.
"""

import api_client
import streamlit as st

ACTION_LABELS = {"follow_up": "Follow-up", "next_question": "Next question",
                 "next_topic": "Next topic", "finish": "Interview finished"}


def init_state(key: str) -> None:
    st.session_state.setdefault(key, None)  # latest InterviewStatusResponse as a dict
    st.session_state.setdefault(f"{key}_error", None)


def set_error(key: str, message: str | None) -> None:
    st.session_state[f"{key}_error"] = message


def show_error(key: str) -> None:
    if st.session_state.get(f"{key}_error"):
        st.error(st.session_state[f"{key}_error"])


# ----------------------------------------------------------------- callbacks
def _submit_answer(key: str, thread_id: str, question_id: str):
    answer = st.session_state.get(f"{key}_answer_{question_id}", "").strip()
    if not answer:
        set_error(key, "Type an answer first (or write what you know, even partially).")
        return
    try:
        with st.spinner("Evaluating your answer..."):
            st.session_state[key] = api_client.submit_text_answer(thread_id, question_id, answer)
        set_error(key, None)
    except api_client.BackendError as error:
        set_error(key, str(error))
        if str(error).startswith("409"):
            # Someone (another tab, a rerun) already answered: reload the real state.
            st.session_state[key] = api_client.get_interview(thread_id)


def _retry(key: str, thread_id: str):
    try:
        with st.spinner("Retrying..."):
            st.session_state[key] = api_client.retry(thread_id)
        set_error(key, None)
    except api_client.BackendError as error:
        set_error(key, str(error))


def _load(key: str):
    try:
        st.session_state[key] = api_client.get_interview(st.session_state[f"{key}_load_id"].strip())
        set_error(key, None)
    except api_client.BackendError as error:
        set_error(key, str(error))


def _reset(key: str):
    st.session_state[key] = None
    set_error(key, None)


def continue_unfinished(key: str) -> None:
    with st.expander("Continue an unfinished interview"):
        st.text_input("Interview ID", key=f"{key}_load_id")
        st.button("Load interview", on_click=_load, args=(key,), key=f"{key}_load_button")


# ----------------------------------------------------------------- views
def render_interview(key: str) -> None:
    """Progress, the current question or the final report, for st.session_state[key]."""
    interview = st.session_state[key]
    _show_progress(interview)
    if interview["status"] == "completed":
        _show_last_evaluation(interview)
        show_report(interview["report"])
        st.button("Start a new interview", on_click=_reset, args=(key,))
    elif interview["status"] == "needs_retry":
        st.warning(interview.get("error") or "The last step did not finish.")
        st.button("Retry", type="primary", on_click=_retry, args=(key, interview["thread_id"]))
    else:
        _show_last_evaluation(interview)
        _show_question(key, interview)


def _show_progress(interview: dict):
    left, right = st.columns(2)
    left.metric("Answered", f"{interview['questions_answered']} / ~{interview['planned_questions']}")
    right.metric("Time", f"{interview['elapsed_minutes']} / {interview['duration_minutes']} min")
    st.caption(f"Interview ID: `{interview['thread_id']}` (use it to continue later)")


def _show_last_evaluation(interview: dict):
    evaluation = interview.get("last_evaluation")
    decision = interview.get("last_decision")
    if decision:
        source = "AI judgement" if decision["decided_by"] == "llm" else "rule"
        st.caption(f"Interviewer decision: **{ACTION_LABELS[decision['action']]}** ({source}): {decision['reason']}")
    if evaluation:
        with st.expander(f"Feedback on your last answer: {evaluation['overall_score']}/10"):
            st.write(evaluation["feedback"])
            if evaluation["missing_concepts"]:
                st.write("Missed points:")
                for point in evaluation["missing_concepts"]:
                    st.write(f"- {point}")


def _show_question(key: str, interview: dict):
    question = interview["question"]
    label = "Follow-up question" if question["is_follow_up"] else "Question"
    st.subheader(f"{label} · {question['topic']}")
    details = [question["question_type"].replace("_", " "), question["difficulty"]]
    if question.get("project"):
        details.append(f"about your project: {question['project']}")
    st.caption(" · ".join(details))
    st.markdown(f"### {question['text']}")
    st.text_area("Your answer", key=f"{key}_answer_{question['question_id']}", height=200)
    st.button("Submit answer", type="primary", on_click=_submit_answer,
              args=(key, interview["thread_id"], question["question_id"]))
    if question.get("sources"):
        with st.expander("Documentation this question is based on"):
            for source in question["sources"]:
                st.write(f"- [{source['section']}]({source['url']})")


def show_report(report: dict):
    st.header("Interview report")
    st.metric("Overall score", f"{report['overall_score']} / 10")
    st.write(report["summary"])
    if report.get("previous_comparison"):
        st.info(f"Compared with your previous interview: {report['previous_comparison']}")

    st.subheader("Topic scores")
    for item in report["topic_scores"]:
        st.write(f"**{item['topic']}** ({item['importance']}): {item['average_score']}/10 "
                 f"over {item['questions_answered']} question(s)")

    for title, field in [("Strengths", "strengths"), ("Weaknesses", "weaknesses"),
                         ("Missing concepts", "missing_concepts"),
                         ("Recommended learning topics", "recommended_learning_topics")]:
        if report[field]:
            st.subheader(title)
            for line in report[field]:
                st.write(f"- {line}")
    st.subheader("Communication")
    st.write(report["communication_feedback"])
