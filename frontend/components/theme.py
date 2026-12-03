"""Small shared styling for the normal (non-interview) pages.

Colours come from .streamlit/config.toml; this adds card and heading styles that
Streamlit has no setting for, so the setup, report and history pages look like
the interview stage.
"""

import streamlit as st

CSS = """<style>
  .block-container {padding-top: 2.2rem; max-width: 1180px;}
  h1 {font-weight: 700; letter-spacing: -0.02em;}
  .hero-sub {color: #98a1c8; font-size: 1.05rem; margin-top: -0.6rem; margin-bottom: 1.4rem;}
  .card {background: #121933; border: 1px solid rgba(148,163,255,.14); border-radius: 16px;
         padding: 1.1rem 1.3rem; height: 100%;}
  .card h3 {margin: 0 0 .35rem; font-size: 1.15rem;}
  .card p {color: #98a1c8; margin: 0; line-height: 1.5;}
  .pill {display: inline-block; font-size: .78rem; padding: 2px 10px; border-radius: 999px; margin: 0 6px 6px 0;
         background: #1a2347; border: 1px solid rgba(148,163,255,.14); color: #c7ccf0;}
  .pill.weak {color: #fecdd3; border-color: rgba(244,63,94,.4); background: rgba(244,63,94,.1);}
  .pill.strong {color: #a7f3d0; border-color: rgba(52,211,153,.4); background: rgba(52,211,153,.1);}
  .muted {color: #98a1c8;}
  [data-testid="stMetric"] {background: #121933; border: 1px solid rgba(148,163,255,.14); border-radius: 14px;
         padding: .7rem 1rem;}
  [data-testid="stElementContainer"]:has(style) {display: none;}
</style>"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def card(title: str, text: str) -> None:
    st.markdown(f'<div class="card"><h3>{title}</h3><p>{text}</p></div>', unsafe_allow_html=True)


def pills(items: list[str], kind: str = "") -> str:
    """HTML for a row of small labels (items are escaped)."""
    from html import escape

    return "".join(f'<span class="pill {kind}">{escape(item)}</span>' for item in items)
