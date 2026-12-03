"""Resume-based interview page (voice or typed answers).

Step 1: upload a PDF resume (+ optional job description) -> the backend extracts a profile,
        finds the supported topics and the gaps against the job.
Step 2: review what was found, pick the duration, start.
"""

import api_client
import streamlit as st
from components import interview_ui, theme

KEY = "resume_interview"

st.set_page_config(page_title="Resume Interview", page_icon="📄", layout="wide")
interview_ui.init_state(KEY)
if not interview_ui.stage_active(KEY):  # the voice stage uses the whole screen
    theme.apply_theme()
    st.title("Resume-based interview")
    st.markdown('<p class="hero-sub">Upload your resume (and optionally a job description). Ava finds the gaps and asks about your real projects.</p>', unsafe_allow_html=True)
st.session_state.setdefault("resume_upload", None)


def analyse_resume():
    file = st.session_state.resume_file
    if file is None:
        interview_ui.set_error(KEY, "Upload a PDF resume first.")
        return
    try:
        with st.spinner("Reading your resume..."):
            st.session_state.resume_upload = api_client.upload_resume(
                st.session_state.resume_candidate_id.strip() or "anonymous",
                file.getvalue(), file.name, st.session_state.job_description,
            )
        interview_ui.set_error(KEY, None)
    except api_client.BackendError as error:
        interview_ui.set_error(KEY, str(error))


def start_interview():
    upload = st.session_state.resume_upload
    try:
        with st.spinner("Planning your interview and preparing the first question..."):
            st.session_state[KEY] = api_client.start_resume_interview(
                upload["candidate_id"], upload["resume_id"], st.session_state.resume_duration)
        interview_ui.set_error(KEY, None)
    except api_client.BackendError as error:
        interview_ui.set_error(KEY, str(error))


def show_upload():
    st.text_input("Candidate ID", key="resume_candidate_id", value="candidate-1")
    st.file_uploader("Resume (PDF)", type=["pdf"], key="resume_file")
    st.text_area("Job description (optional)", key="job_description", height=150,
                 placeholder="Paste the job description to focus the interview on its requirements.")
    st.button("Analyse resume", type="primary", on_click=analyse_resume)
    st.caption("Only the extracted profile is stored, not your resume file.")
    interview_ui.continue_unfinished(KEY)


def show_analysis(upload: dict):
    profile = upload["profile"]
    st.subheader("What we found")
    st.write(f"**Experience:** {profile['years_of_experience']} years. {profile['experience_summary']}")
    st.write("**Technologies:** " + ", ".join(profile["programming_languages"] + profile["frameworks_and_tools"]))
    if profile["projects"]:
        st.write("**Projects:**")
        for project in profile["projects"]:
            st.write(f"- **{project['name']}**: {project['summary']}")

    st.subheader("Interview focus")
    if not upload["topics"]:
        st.warning("No supported topics (Python, Machine Learning, RAG, LangChain and LangGraph, FastAPI) were found.")
        return
    for item in upload["topics"]:
        projects = f" · projects: {', '.join(item['projects'])}" if item["projects"] else ""
        st.write(f"- **{item['topic']}** ({item['importance']}): {item['reason']}{projects}")
    st.caption(f"Starting difficulty from your experience: {upload['suggested_difficulty']}. "
               "A 15-minute interview covers the top 3 topics, a 30-minute one the top 4.")
    st.radio("Duration (minutes)", [15, 30], horizontal=True, key="resume_duration")
    st.button("Start interview", type="primary", on_click=start_interview)


interview_ui.show_error(KEY)
if st.session_state[KEY] is not None:
    interview_ui.render_interview(KEY)
elif st.session_state.resume_upload is None:
    show_upload()
else:
    show_analysis(st.session_state.resume_upload)
