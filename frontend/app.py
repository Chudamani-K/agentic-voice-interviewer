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

CARDS = [
    ("📄 Resume interview",
     "Upload your resume and an optional job description. Ava finds the gaps against the job and asks how you "
     "used each technology in your own projects.",
     "Start resume interview", "pages/1_Resume_Interview.py", "primary"),
    ("📝 Topic interview",
     "Choose from Python, Machine Learning, RAG, LangChain and LangGraph, and FastAPI. Pick a difficulty and a "
     "15 or 30 minute interview.",
     "Start topic interview", "pages/2_Topic_Interview.py", "primary"),
    ("📈 History and progress",
     "See every past interview, your topic scores over time, the concepts to work on, and the full report for "
     "each interview.",
     "Open history", "pages/3_Interview_History.py", "secondary"),
]
for column, (title, text, label, page, kind) in zip(st.columns(3, gap="medium"), CARDS):
    with column, st.container(border=True):
        theme.card_text(title, text)
        if st.button(label, type=kind, use_container_width=True, key=f"go_{page}"):
            st.switch_page(page)

st.write("")
st.subheader("How an interview works")
STEPS = [
    ("Plan", "A planner agent weighs your topics, resume, job description and past results."),
    ("Ask", "Ava speaks each question. Answer with the microphone (push to talk) or type."),
    ("Evaluate", "Your answer is scored against key points from the official docs, with feedback."),
    ("Adapt", "Follow-ups on gaps, harder questions when you do well, and a final report."),
]
for number, (column, (title, text)) in enumerate(zip(st.columns(4, gap="medium"), STEPS), start=1):
    with column, st.container(border=True):
        st.markdown(f'<span class="step-number">{number}</span>', unsafe_allow_html=True)
        theme.card_text(title, text, equal_height=False)
