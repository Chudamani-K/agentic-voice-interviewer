"""Streamlit entry point.

Run (from the project root):  streamlit run frontend/app.py
"""

import api_client
import streamlit as st

st.set_page_config(page_title="AI Voice Interviewer", page_icon="🎙️")

st.title("AI Voice Interviewer")
st.write(
    "Practice technical interviews with an AI interviewer that plans the interview, "
    "asks adaptive questions, evaluates your answers and writes a final report."
)

if api_client.health():
    st.success("Backend is running.")
else:
    st.error(f"Backend not reachable at {api_client.BACKEND_URL}. Start it with: uvicorn backend.main:app")

st.page_link("pages/1_Resume_Interview.py", label="Start a resume-based interview", icon="📄")
st.page_link("pages/2_Topic_Interview.py", label="Start a topic-based interview", icon="📝")
st.caption("Voice answers and the animated interviewer are integrated in later phases.")
