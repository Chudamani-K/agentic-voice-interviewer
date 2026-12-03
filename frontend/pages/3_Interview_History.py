"""Interview history: past interviews, progress over time, weak/strong concepts, full reports.

Data comes from the long-term memory endpoints (PostgreSQL):
  GET /candidates/{id}/interviews, /candidates/{id}/progress, /candidates/{id}/interviews/{interview_id}
"""

import api_client
import streamlit as st
from components import interview_ui, theme

st.set_page_config(page_title="Interview History", page_icon="📈", layout="wide")
theme.apply_theme()
st.title("Interview history")
st.markdown('<p class="hero-sub">Your past interviews, how your topic scores changed, and every report.</p>',
            unsafe_allow_html=True)

st.session_state.setdefault("history_open", None)  # interview_id whose report is open


def continue_interview(interview_id: str, mode: str):
    """Load an unfinished interview into the matching interview page and switch to it."""
    status = api_client.get_interview(interview_id)
    key = "resume_interview" if mode == "resume" else "topic_interview"
    interview_ui.init_state(key)
    st.session_state[key] = status
    # st.switch_page cannot run inside a callback; the page switches on the rerun below.
    st.session_state.history_switch_to = "pages/1_Resume_Interview.py" if mode == "resume" else "pages/2_Topic_Interview.py"


if st.session_state.get("history_switch_to"):
    st.switch_page(st.session_state.pop("history_switch_to"))


def trend_chart(trend: list[dict]):
    """Topic score per interview over time: one line per topic, fixed colour per topic."""
    import altair as alt
    import pandas as pd

    data = pd.DataFrame(trend)
    data["completed_at"] = pd.to_datetime(data["completed_at"])
    topics = [topic for topic in interview_ui.TOPIC_COLORS if topic in set(data["topic"])]
    color = alt.Color("topic:N", title="Topic",
                      scale=alt.Scale(domain=topics, range=[interview_ui.TOPIC_COLORS[t] for t in topics]),
                      legend=alt.Legend(orient="top", labelColor="#111827", titleColor="#5b6478"))
    base = alt.Chart(data).encode(
        x=alt.X("completed_at:T", title=None,
                axis=alt.Axis(labelColor="#5b6478", grid=False, format="%d %b %H:%M", tickCount=6)),
        y=alt.Y("average_score:Q", scale=alt.Scale(domain=[0, 10]), title="Score (0-10)",
                axis=alt.Axis(**interview_ui.AXIS)),
        color=color,
        tooltip=[alt.Tooltip("topic:N", title="Topic"), alt.Tooltip("average_score:Q", title="Score"),
                 alt.Tooltip("completed_at:T", title="Date", format="%d %b %Y %H:%M")],
    )
    lines = base.mark_line(strokeWidth=2)
    points = base.mark_point(size=70, filled=True, stroke="#ffffff", strokeWidth=2)
    return (lines + points).properties(height=280).configure_view(stroke=None).configure(background="transparent")


candidate_id = st.text_input("Candidate ID", value="candidate-1").strip()
if not candidate_id:
    st.stop()

try:
    interviews = api_client.get_history(candidate_id)
    progress = api_client.get_progress(candidate_id)
except api_client.BackendError as error:
    st.error(str(error))
    st.stop()

if not interviews:
    st.info("No interviews yet for this candidate ID. Start a resume or topic interview first.")
    st.stop()

completed = [item for item in interviews if item["completed_at"]]
left, middle, right = st.columns(3)
left.metric("Interviews", len(interviews), help="Completed and unfinished")
middle.metric("Completed", len(completed))
if len(completed) >= 2:
    right.metric("Latest overall score", f"{completed[0]['overall_score']:.1f} / 10",
                 delta=f"{completed[0]['overall_score'] - completed[1]['overall_score']:+.1f} vs previous")
elif completed:
    right.metric("Latest overall score", f"{completed[0]['overall_score']:.1f} / 10")

chart_column, concepts_column = st.columns([3, 2])
with chart_column:
    st.subheader("Progress by topic")
    if progress["topic_score_trend"]:
        st.altair_chart(trend_chart(progress["topic_score_trend"]), use_container_width=True)
        with st.expander("Progress as a table"):
            st.dataframe([{"Date": row["completed_at"][:16], "Topic": row["topic"], "Score": row["average_score"]}
                          for row in progress["topic_score_trend"]], hide_index=True, use_container_width=True)
    else:
        st.caption("Finish an interview to see your progress.")
with concepts_column:
    st.subheader("Concepts to work on")
    weak = [concept for concepts in progress["weak_concepts"].values() for concept in concepts]
    st.markdown(theme.pills(weak, "weak") or '<span class="muted">None yet</span>', unsafe_allow_html=True)
    st.caption("Average score below 5 in past interviews. These are re-tested first next time.")
    st.subheader("Strong concepts")
    strong = [concept for concepts in progress["strong_concepts"].values() for concept in concepts]
    st.markdown(theme.pills(strong, "strong") or '<span class="muted">None yet</span>', unsafe_allow_html=True)

st.subheader("All interviews")
for item in interviews:
    started = item["started_at"][:16].replace("T", " ")
    score = f"{item['overall_score']:.1f} / 10" if item["overall_score"] is not None else "unfinished"
    with st.container(border=True):
        row = st.columns([2.2, 3, 1.2, 1.2, 1.6], vertical_alignment="center")
        row[0].write(f"**{started}**")
        row[1].write(", ".join(item["topics"]) + f" · {item['mode']} · {item['duration_minutes']} min")
        row[2].markdown(f"**{score}**" if item["completed_at"] else theme.pills(["unfinished"]), unsafe_allow_html=True)
        row[3].write(f"{item['answers']} answers")
        if item["completed_at"]:
            if row[4].button("Open report", key=f"open_{item['interview_id']}", use_container_width=True):
                st.session_state.history_open = item["interview_id"]
        else:
            row[4].button("Continue", type="primary", key=f"continue_{item['interview_id']}", use_container_width=True,
                          on_click=continue_interview, args=(item["interview_id"], item["mode"]))

if st.session_state.history_open:
    st.divider()
    try:
        detail = api_client.get_interview_detail(candidate_id, st.session_state.history_open)
        interview_ui.show_report(detail["report"], detail["questions"], interview_id=detail["interview_id"])
    except api_client.BackendError as error:
        st.error(str(error))
