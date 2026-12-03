"""Interview views shared by the topic and resume interview pages.

While a question is pending, the page shows the one-screen voice interview stage
(components/avatar.py): Ava speaks the question (Edge TTS via the API), the candidate
answers with push-to-talk (transcribed by the API with Faster-Whisper) or by typing,
checks the transcript, and submits. The report, retry and setup screens are normal
Streamlit widgets.

Streamlit re-runs the page script after every interaction, so:
- each browser event from the stage has an id and is handled only once;
- button callbacks (on_click) are used for the other backend calls;
- the backend also rejects an answer for a question that is no longer pending (HTTP 409).

`key` keeps each page's interview separate in the shared session state.
"""

import base64

import api_client
import streamlit as st
from components.avatar import render_interview_stage

ACTION_LABELS = {"follow_up": "Follow-up", "next_question": "Next question",
                 "next_topic": "Next topic", "finish": "Interview finished"}

# While the stage is shown it owns the whole window (100vh x 100vw): hide Streamlit's header,
# sidebar, padding and element gaps, and stop the page itself from scrolling.
FULL_SCREEN_CSS = """<style>
  header, footer, [data-testid="stToolbar"], [data-testid="stSidebar"],
  [data-testid="stSidebarCollapsedControl"], [data-testid="stDecoration"] {display: none !important;}
  html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    overflow: hidden !important; height: 100vh !important; background: #0b1020;}
  .block-container, [data-testid="stMainBlockContainer"] {padding: 0 !important; max-width: 100% !important;}
  [data-testid="stVerticalBlock"] {gap: 0 !important;}
  /* the element holding this <style> takes no space (the CSS still applies) */
  [data-testid="stElementContainer"]:has(style), .stMarkdown:has(style) {display: none !important;}
  iframe {display: block; width: 100vw !important;}
</style>"""


def init_state(key: str) -> None:
    st.session_state.setdefault(key, None)  # latest InterviewStatusResponse as a dict
    st.session_state.setdefault(f"{key}_error", None)
    st.session_state.setdefault(f"{key}_answer_state", None)  # result of the last stage event
    st.session_state.setdefault(f"{key}_handled", set())  # stage event ids already handled
    st.session_state.setdefault(f"{key}_audio", {})  # question_id -> MP3 bytes or None
    st.session_state.setdefault(f"{key}_model", "base")  # Whisper model chosen in the stage


def stage_active(key: str) -> bool:
    """True while a question is pending, i.e. the full-screen voice stage is shown."""
    interview = st.session_state.get(key)
    return bool(interview) and interview["status"] == "waiting_for_answer"


def set_error(key: str, message: str | None) -> None:
    st.session_state[f"{key}_error"] = message


def show_error(key: str) -> None:
    if st.session_state.get(f"{key}_error"):
        st.error(st.session_state[f"{key}_error"])


# ----------------------------------------------------------------- callbacks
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


# ----------------------------------------------------------------- page body
def render_interview(key: str) -> None:
    """The voice stage while a question is pending, otherwise the report or a retry button."""
    interview = st.session_state[key]
    if interview["status"] == "waiting_for_answer":
        _render_voice_stage(key, interview)
        return
    _show_progress(interview)
    if interview["status"] == "completed":
        _show_last_decision(interview)
        show_report(interview["report"])
        st.button("Start a new interview", on_click=_reset, args=(key,))
    else:  # needs_retry
        st.warning(interview.get("error") or "The last step did not finish.")
        st.button("Retry", type="primary", on_click=_retry, args=(key, interview["thread_id"]))


def _render_voice_stage(key: str, interview: dict) -> None:
    st.markdown(FULL_SCREEN_CSS, unsafe_allow_html=True)
    question = interview["question"]
    audio_cache = st.session_state[f"{key}_audio"]
    if question["question_id"] not in audio_cache:
        audio_cache[question["question_id"]] = api_client.get_question_audio(interview["thread_id"],
                                                                              question["question_id"])
    event = render_interview_stage(
        question_id=question["question_id"],
        question_text=question["text"],
        question_audio=audio_cache[question["question_id"]],
        answer_state=st.session_state[f"{key}_answer_state"],
        header=_stage_header(interview),
        whisper_model=st.session_state[f"{key}_model"],
        key=f"{key}_stage",
    )
    handled = st.session_state[f"{key}_handled"]
    if event and event.get("event_id") not in handled:
        handled.add(event["event_id"])
        _handle_stage_event(key, interview, event)


def _stage_header(interview: dict) -> dict:
    question = interview["question"]
    tags = [{"text": question["question_type"].replace("_", " "), "kind": ""},
            {"text": question["difficulty"], "kind": ""}]
    if question["is_follow_up"]:
        tags.insert(0, {"text": "Follow-up", "kind": "follow-up"})
    if question.get("project"):
        tags.append({"text": f"Your project: {question['project']}", "kind": "project"})

    decision_text = ""
    decision = interview.get("last_decision")
    if decision and decision["action"] in ("follow_up", "next_topic"):
        who = "AI judgement" if decision["decided_by"] == "llm" else "Rule"
        decision_text = f"{ACTION_LABELS[decision['action']]} ({who}): {decision['reason']}"

    evaluation = interview.get("last_evaluation")
    return {
        "title": "AI Technical Interview",
        "progress": f"Answered {interview['questions_answered']} · ~{interview['planned_questions']} planned",
        "question_meta": question["topic"],
        "finished": False,
        "elapsed_seconds": interview["elapsed_minutes"] * 60,
        "tags": tags,
        "decision": decision_text,
        "last_feedback": {"score": evaluation["overall_score"], "text": evaluation["feedback"]} if evaluation else None,
    }


def _handle_stage_event(key: str, interview: dict, event: dict) -> None:
    thread_id, question_id = interview["thread_id"], interview["question"]["question_id"]
    kind = event.get("type")

    if kind == "audio":  # transcribe only; the candidate checks the text before submitting
        try:
            result = api_client.transcribe(thread_id, base64.b64decode(event["audio_b64"]), event.get("mime", ""),
                                           st.session_state[f"{key}_model"])
            st.session_state[f"{key}_answer_state"] = {
                "event_id": event["event_id"], "status": "transcribed", "transcript": result["text"],
                "seconds": result["processing_seconds"], "model": result["model"]}
        except api_client.BackendError as error:
            st.session_state[f"{key}_answer_state"] = {"event_id": event["event_id"], "status": "error",
                                                       "message": _clean_error(error)}
        st.rerun()

    elif kind == "submit":
        input_type = "audio" if event.get("source") == "voice" else "text"
        try:
            st.session_state[key] = api_client.submit_text_answer(thread_id, question_id, event["answer"], input_type)
            st.session_state[f"{key}_answer_state"] = None
        except api_client.BackendError as error:
            if str(error).startswith("409"):  # already answered (another tab): show the real state
                st.session_state[key] = api_client.get_interview(thread_id)
                st.session_state[f"{key}_answer_state"] = None
            else:
                st.session_state[f"{key}_answer_state"] = {"event_id": event["event_id"], "status": "submit_failed",
                                                           "message": _clean_error(error)}
        st.rerun()

    elif kind == "model":
        st.session_state[f"{key}_model"] = event["model"] if event.get("model") in ("base", "small") else "base"
        st.rerun()


def _clean_error(error: Exception) -> str:
    text = str(error)
    return text.split(": ", 1)[1] if text[:3].isdigit() and ": " in text else text


# ----------------------------------------------------------------- report screens
def _show_progress(interview: dict):
    left, right = st.columns(2)
    left.metric("Answered", f"{interview['questions_answered']} / ~{interview['planned_questions']}")
    right.metric("Time", f"{interview['elapsed_minutes']} / {interview['duration_minutes']} min")
    st.caption(f"Interview ID: `{interview['thread_id']}` (use it to continue later)")


def _show_last_decision(interview: dict):
    decision = interview.get("last_decision")
    if decision:
        source = "AI judgement" if decision["decided_by"] == "llm" else "rule"
        st.caption(f"Interviewer decision: **{ACTION_LABELS[decision['action']]}** ({source}): {decision['reason']}")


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
