"""Topic-based interview page (Phase 1: typed answers only).

Streamlit re-runs this whole script after every interaction. To avoid duplicate
requests, backend calls happen only inside button callbacks (on_click), and the
latest interview status is kept in st.session_state. The backend also rejects
an answer for a question that is no longer pending (HTTP 409).
"""

import api_client
import streamlit as st

st.set_page_config(page_title="Topic Interview", page_icon="📝")
st.title("Topic-based interview")

if "interview" not in st.session_state:
    st.session_state.interview = None  # latest InterviewStatusResponse as a dict
if "error" not in st.session_state:
    st.session_state.error = None


# ----------------------------------------------------------------- callbacks
def start_interview():
    if not st.session_state.topics:
        st.session_state.error = "Select at least one topic."
        return
    try:
        with st.spinner("Planning your interview and preparing the first question..."):
            st.session_state.interview = api_client.start_interview(
                st.session_state.candidate_id.strip() or "anonymous",
                st.session_state.topics,
                st.session_state.difficulty,
                st.session_state.duration,
            )
        st.session_state.error = None
    except api_client.BackendError as error:
        st.session_state.error = str(error)


def submit_answer(thread_id: str, question_id: str):
    answer = st.session_state.get(f"answer_{question_id}", "").strip()
    if not answer:
        st.session_state.error = "Type an answer first (or write what you know, even partially)."
        return
    try:
        with st.spinner("Evaluating your answer..."):
            st.session_state.interview = api_client.submit_text_answer(thread_id, question_id, answer)
        st.session_state.error = None
    except api_client.BackendError as error:
        st.session_state.error = str(error)
        if str(error).startswith("409"):
            # Someone (another tab, a rerun) already answered: reload the real state.
            st.session_state.interview = api_client.get_interview(thread_id)


def resume_interview():
    try:
        st.session_state.interview = api_client.get_interview(st.session_state.resume_thread_id.strip())
        st.session_state.error = None
    except api_client.BackendError as error:
        st.session_state.error = str(error)


def retry(thread_id: str):
    try:
        with st.spinner("Retrying..."):
            st.session_state.interview = api_client.retry(thread_id)
        st.session_state.error = None
    except api_client.BackendError as error:
        st.session_state.error = str(error)


def new_interview():
    st.session_state.interview = None
    st.session_state.error = None


# ----------------------------------------------------------------- views
def show_setup():
    try:
        options = api_client.get_options()
    except api_client.BackendError as error:
        st.error(str(error))
        st.stop()

    st.text_input("Candidate ID", key="candidate_id", value="candidate-1",
                  help="Used later (Phase 5) to remember your previous interviews.")
    st.multiselect("Topics", options["topics"], key="topics")
    st.select_slider("Difficulty", options["difficulties"], value="medium", key="difficulty")
    st.radio("Duration (minutes)", options["durations"], horizontal=True, key="duration")
    st.button("Start interview", type="primary", on_click=start_interview)

    with st.expander("Continue an unfinished interview"):
        st.text_input("Interview ID", key="resume_thread_id")
        st.button("Load interview", on_click=resume_interview)


def show_progress(interview: dict):
    left, right = st.columns(2)
    left.metric("Answered", f"{interview['questions_answered']} / ~{interview['planned_questions']}")
    right.metric("Time", f"{interview['elapsed_minutes']} / {interview['duration_minutes']} min")
    st.caption(f"Interview ID: `{interview['thread_id']}` (use it to continue later)")


ACTION_LABELS = {"follow_up": "Follow-up", "next_question": "Next question",
                 "next_topic": "Next topic", "finish": "Interview finished"}


def show_last_evaluation(interview: dict):
    evaluation = interview.get("last_evaluation")
    decision = interview.get("last_decision")
    if decision:
        source = "AI judgement" if decision["decided_by"] == "llm" else "rule"
        st.caption(f"Interviewer decision: **{ACTION_LABELS[decision['action']]}** "
                   f"({source}): {decision['reason']}")
    if evaluation:
        with st.expander(f"Feedback on your last answer: {evaluation['overall_score']}/10"):
            st.write(evaluation["feedback"])
            if evaluation["missing_concepts"]:
                st.write("Missed points:")
                for point in evaluation["missing_concepts"]:
                    st.write(f"- {point}")


def show_question(interview: dict):
    question = interview["question"]
    label = "Follow-up question" if question["is_follow_up"] else "Question"
    st.subheader(f"{label} · {question['topic']}")
    st.caption(f"{question['question_type'].replace('_', ' ')} · {question['difficulty']}")
    st.markdown(f"### {question['text']}")
    st.text_area("Your answer", key=f"answer_{question['question_id']}", height=200)
    st.button(
        "Submit answer", type="primary", on_click=submit_answer,
        args=(interview["thread_id"], question["question_id"]),
    )


def show_report(report: dict):
    st.header("Interview report")
    st.metric("Overall score", f"{report['overall_score']} / 10")
    st.write(report["summary"])

    st.subheader("Topic scores")
    for item in report["topic_scores"]:
        st.write(f"**{item['topic']}** ({item['importance']}): {item['average_score']}/10 "
                 f"over {item['questions_answered']} question(s)")

    for title, key in [("Strengths", "strengths"), ("Weaknesses", "weaknesses"),
                       ("Missing concepts", "missing_concepts"),
                       ("Recommended learning topics", "recommended_learning_topics")]:
        if report[key]:
            st.subheader(title)
            for line in report[key]:
                st.write(f"- {line}")
    st.subheader("Communication")
    st.write(report["communication_feedback"])


# ----------------------------------------------------------------- page
if st.session_state.error:
    st.error(st.session_state.error)

interview = st.session_state.interview
if interview is None:
    show_setup()
else:
    show_progress(interview)
    if interview["status"] == "completed":
        show_last_evaluation(interview)
        show_report(interview["report"])
        st.button("Start a new interview", on_click=new_interview)
    elif interview["status"] == "needs_retry":
        st.warning(interview.get("error") or "The last step did not finish.")
        st.button("Retry", type="primary", on_click=retry, args=(interview["thread_id"],))
    else:
        show_last_evaluation(interview)
        show_question(interview)
