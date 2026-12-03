"""Streamlit entry point (home page).

Run (from the project root):  streamlit run frontend/app.py
"""

import api_client
import streamlit as st
from components import theme

st.set_page_config(page_title="AI Voice Interviewer", page_icon="🎙️", layout="wide")
theme.apply_theme()

st.title("AI Voice Interviewer")
st.markdown(
    '<p class="hero-sub">Practice technical interviews out loud with Ava, an AI interviewer that plans the '
    "interview, asks adaptive questions grounded in official documentation, scores your answers and "
    "remembers what to re-test next time.</p>",
    unsafe_allow_html=True,
)

if not api_client.health():
    st.error(f"The backend is not reachable at {api_client.BACKEND_URL}. "
             "Start it with: python -m uvicorn backend.main:app --port 8000")

resume, topic, history = st.columns(3)
with resume:
    theme.card("📄 Resume interview",
               "Upload your resume and an optional job description. Ava finds the gaps against the job "
               "and asks how you used each technology in your own projects.")
    st.page_link("pages/1_Resume_Interview.py", label="Start a resume interview", icon="➡️")
with topic:
    theme.card("📝 Topic interview",
               "Choose from Python, Machine Learning, RAG, LangChain and LangGraph, and FastAPI. "
               "Pick a difficulty and a 15 or 30 minute interview.")
    st.page_link("pages/2_Topic_Interview.py", label="Start a topic interview", icon="➡️")
with history:
    theme.card("📈 History and progress",
               "See every past interview, your topic scores over time, the concepts to work on, "
               "and the full report for each interview.")
    st.page_link("pages/3_Interview_History.py", label="Open history", icon="➡️")

st.write("")
st.subheader("How an interview works")
steps = st.columns(4)
for column, (title, text) in zip(steps, [
    ("1. Plan", "A planner agent weighs your topics, resume, job description and past results."),
    ("2. Ask", "Ava speaks each question. Answer with the microphone (push to talk) or type."),
    ("3. Evaluate", "Your answer is scored against key points from the official docs, with feedback."),
    ("4. Adapt", "Follow-ups on gaps, harder questions when you do well, and a final report."),
]):
    with column:
        theme.card(title, text)
