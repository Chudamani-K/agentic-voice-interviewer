"""Shared light styling for the normal (non-interview) pages.

Colours come from .streamlit/config.toml; this adds what Streamlit has no setting for:
card containers (st.container(border=True)), real-looking buttons (primary = filled,
secondary = outlined, both with hover and keyboard-focus states), labels and metric tiles.
"""

import streamlit as st

CSS = """<style>
  :root { --ink: #111827; --muted: #5b6478; --line: #e3e7f0; --accent: #4f46e5; --accent-dark: #4338ca; }
  .block-container {padding-top: 2rem; max-width: 1180px;}
  h1 {font-weight: 750; letter-spacing: -0.02em; color: var(--ink);}
  h2, h3 {color: var(--ink);}
  .hero-sub {color: var(--muted); font-size: 1.05rem; margin-top: -0.5rem; margin-bottom: 1.2rem; line-height: 1.55;}
  .muted {color: var(--muted);}
  .card-title {font-size: 1.15rem; font-weight: 650; color: var(--ink); margin: 0 0 .3rem;}
  .card-text {color: var(--muted); line-height: 1.55; margin: 0 0 .9rem; min-height: 7.8em;}  /* equal card heights */
  .step-text .card-text {min-height: 0;}
  /* home-page cards: equal height within a row, button pinned to the bottom (step cards are left alone) */
  [data-testid="stColumn"] > [data-testid="stVerticalBlock"] >
      [data-testid="stLayoutWrapper"]:has(.card-text):not(:has(.step-text)) {flex-grow: 1;}
  [data-testid="stColumn"] > [data-testid="stVerticalBlock"] >
      [data-testid="stLayoutWrapper"]:has(.card-text):not(:has(.step-text))
      [data-testid="stElementContainer"]:has(> .stButton) {margin-top: auto;}
  .step-number {display: inline-grid; place-items: center; width: 28px; height: 28px; border-radius: 50%;
                background: #eef0ff; color: var(--accent); font-weight: 700; margin-bottom: .45rem;}

  /* cards = bordered containers */
  [data-testid="stVerticalBlockBorderWrapper"] {background: #ffffff; border: 1px solid var(--line) !important;
         border-radius: 16px !important; box-shadow: 0 1px 2px rgba(17,24,39,.04), 0 6px 18px rgba(17,24,39,.05);}

  /* buttons */
  .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
         border-radius: 10px; font-weight: 600; padding: .55rem 1.1rem; min-height: 2.6rem;
         transition: background .15s, box-shadow .15s, transform .05s, border-color .15s;}
  .stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"] {
         background: var(--accent); border: 1px solid var(--accent); color: #fff;
         box-shadow: 0 2px 6px rgba(79,70,229,.25);}
  .stButton > button[kind="primary"]:hover {background: var(--accent-dark); border-color: var(--accent-dark);
         box-shadow: 0 4px 12px rgba(79,70,229,.32);}
  .stButton > button[kind="secondary"] {background: #ffffff; border: 1px solid #cfd5e3; color: var(--ink);}
  .stButton > button[kind="secondary"]:hover {border-color: var(--accent); color: var(--accent); background: #f7f7ff;}
  .stButton > button:active {transform: translateY(1px);}
  .stButton > button:focus-visible {outline: 3px solid rgba(79,70,229,.35); outline-offset: 2px;}

  .pill {display: inline-block; font-size: .8rem; padding: 3px 10px; border-radius: 999px; margin: 0 6px 6px 0;
         background: #f1f3f9; border: 1px solid var(--line); color: #374151;}
  .pill.weak {color: #9f1239; border-color: #fecdd3; background: #fff1f2;}
  .pill.strong {color: #065f46; border-color: #a7f3d0; background: #ecfdf5;}
  [data-testid="stMetric"] {background: #ffffff; border: 1px solid var(--line); border-radius: 14px; padding: .75rem 1rem;
         box-shadow: 0 1px 2px rgba(17,24,39,.04);}
  [data-testid="stElementContainer"]:has(style) {display: none;}
</style>"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def card_text(title: str, text: str, equal_height: bool = True) -> None:
    """Title and description inside an st.container(border=True) card.

    equal_height reserves the same text height in every card of a row, so the buttons line up."""
    css_class = "" if equal_height else ' class="step-text"'
    st.markdown(f'<div{css_class}><p class="card-title">{title}</p><p class="card-text">{text}</p></div>',
                unsafe_allow_html=True)


def pills(items: list[str], kind: str = "") -> str:
    """HTML for a row of small labels (items are escaped)."""
    from html import escape

    return "".join(f'<span class="pill {kind}">{escape(item)}</span>' for item in items)
