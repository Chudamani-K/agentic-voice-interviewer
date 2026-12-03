"""Topic-based interview page (voice or typed answers)."""

import api_client
import streamlit as st
from components import interview_ui, theme

KEY = "topic_interview"

st.set_page_config(page_title="Topic Interview", page_icon="📝", layout="wide")
interview_ui.init_state(KEY)
if not interview_ui.stage_active(KEY):  # the voice stage uses the whole screen
    theme.apply_theme()
    st.title("Topic-based interview")
    st.markdown('<p class="hero-sub">Pick the topics, difficulty and length. Ava plans the interview, asks out loud and adapts to your answers.</p>', unsafe_allow_html=True)


def start_interview():
    if not st.session_state.topics:
        interview_ui.set_error(KEY, "Select at least one topic.")
        return
    try:
        with st.spinner("Planning your interview and preparing the first question..."):
            st.session_state[KEY] = api_client.start_interview(
                st.session_state.candidate_id.strip() or "anonymous",
                st.session_state.topics,
                st.session_state.difficulty,
                st.session_state.duration,
            )
        interview_ui.set_error(KEY, None)
    except api_client.BackendError as error:
        interview_ui.set_error(KEY, str(error))


def show_setup():
    try:
        options = api_client.get_options()
    except api_client.BackendError as error:
        st.error(str(error))
        st.stop()

    form, side = st.columns([3, 2], gap="large")
    with form, st.container(border=True):
        st.text_input("Candidate ID", key="candidate_id", value="candidate-1",
                      help="Your interviews are remembered under this ID to personalise the next ones.")
        st.multiselect("Topics", options["topics"], key="topics", placeholder="Choose one or more topics")
        st.select_slider("Difficulty", options["difficulties"], value="medium", key="difficulty")
        st.radio("Duration (minutes)", options["durations"], horizontal=True, key="duration",
                 format_func=lambda minutes: f"{minutes} min · ~{7 if minutes == 15 else 12} questions")
        st.button("Start interview", type="primary", on_click=start_interview, use_container_width=True)
    with side, st.container(border=True):
        theme.card_text("What to expect", equal_height=False, text=
                        "Ava reads each question aloud. Press the microphone to answer, press it again to stop, "
                        "check the transcript and submit. You can also type. Weak answers on important topics get "
                        "a follow-up; strong answers get harder questions.")
        interview_ui.continue_unfinished(KEY)


interview_ui.show_error(KEY)
if st.session_state[KEY] is None:
    show_setup()
else:
    interview_ui.render_interview(KEY)
