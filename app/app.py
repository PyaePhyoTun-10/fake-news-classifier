# TruthGuard - news article classifier (Streamlit UI).
# Run with: streamlit run app/app.py

import html
import json
import sys
import traceback
from pathlib import Path
from typing import Any, List, Optional

import streamlit as st

# Make sure the project root is importable when the app runs from app/.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import (
    DISCLAIMER,
    STATUS_FAKE,
    STATUS_NO_MODEL,
    STATUS_REAL,
    STATUS_UNCERTAIN,
    PredictionResult,
    Keyword,
    SimilarArticle,
    cache_size,
    clear_cache,
    dataset_summary,
    default_model_key,
    is_ready,
    model_metrics,
    model_names,
    predict_article,
)

st.set_page_config(
    page_title="TruthGuard - News Article Classifier",
    page_icon="\U0001F6E1",
    layout="wide",
    initial_sidebar_state="auto",
)

# Light is the default look. The switch in the sidebar writes its choice here,
# so the mode survives every rerun and keeps the draft text and the last answer.
if st.session_state.get("theme_mode") not in ("Light", "Dark"):
    st.session_state["theme_mode"] = "Light"

THEME = st.session_state["theme_mode"]

# --- Design tokens and styles ----------------------------------------------

CSS = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Newsreader:opsz,wght@6..72,500;6..72,600&family=JetBrains+Mono:wght@400;500&display=swap");

:root {
__TOKENS__
  --radius: 14px;
  --radius-sm: 10px;
  --font-sans: "Plus Jakarta Sans", "Inter", "Segoe UI", Arial, sans-serif;
  --font-serif: "Newsreader", Georgia, "Times New Roman", serif;
  --font-mono: "JetBrains Mono", "Cascadia Mono", Consolas, monospace;
}

html, body, .stApp {
  --text-color: var(--ink);
  --background-color: var(--surface);
  --secondary-background-color: var(--chip-bg);
  --primary-color: var(--crimson);
  background-color: var(--canvas) !important;
  color: var(--ink) !important;
  font-family: var(--font-sans);
  -webkit-font-smoothing: antialiased;
}

[data-testid="stAppViewContainer"], [data-testid="stMain"], section.main {
  background-color: var(--canvas) !important;
}

/* Fluid page shell: wide on desktop, roomy on tablet, edge-to-edge on phones. */
.block-container {
  width: 100%;
  max-width: 1360px;
  margin: 0 auto;
  padding-top: clamp(1.1rem, 2.1vw, 2.1rem);
  padding-bottom: clamp(2rem, 3.2vw, 3.4rem);
  padding-left: clamp(1rem, 3.2vw, 3rem);
  padding-right: clamp(1rem, 3.2vw, 3rem);
}
.block-container [data-testid="stVerticalBlock"] { gap: clamp(0.6rem, 0.9vw, 0.85rem); }

#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stToolbar"] { visibility: hidden; height: 0; }
/* the app toolbar strip keeps a white background from the light theme */
[data-testid="stHeader"], .stApp > header { background: transparent !important; }

/* --- High contrast text for every Streamlit widget ----------------------- */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {
  color: var(--ink) !important;
  font-family: var(--font-sans) !important;
  font-size: 0.88rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.005em !important;
}

[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li { color: var(--ink); }

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
  color: var(--muted) !important;
  font-size: 0.79rem !important;
  line-height: 1.6 !important;
}

[data-testid="stSidebar"] p { color: var(--slate); }

/* --- Expander ----------------------------------------------------------- */
[data-testid="stExpander"] {
  background: var(--surface) !important;
  border: 1px solid var(--hairline) !important;
  border-radius: var(--radius) !important;
  box-shadow: var(--shadow-card);
  overflow: hidden;
  transition: border-color 180ms ease, box-shadow 180ms ease;
}
[data-testid="stExpander"]:hover { border-color: var(--hairline-strong) !important; }
[data-testid="stExpander"] summary { padding: 12px 16px !important; background: var(--surface) !important; }
[data-testid="stExpander"] summary:hover { background: var(--canvas) !important; }
[data-testid="stExpander"] summary p {
  color: var(--ink) !important;
  font-family: var(--font-sans) !important;
  font-size: 0.89rem !important;
  font-weight: 700 !important;
}
[data-testid="stExpander"] summary svg, [data-testid="stExpander"] summary span { color: var(--slate) !important; fill: var(--slate) !important; }
[data-testid="stExpander"] [data-testid="stExpanderDetails"] { padding: 2px 16px 16px !important; }

/* --- Inputs ------------------------------------------------------------- */
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input {
  background: var(--surface) !important;
  color: var(--ink) !important;
  border: 1px solid var(--hairline) !important;
  border-radius: var(--radius-sm) !important;
  font-family: var(--font-sans) !important;
  font-size: 0.97rem !important;
  line-height: 1.66 !important;
  padding: 14px 16px !important;
  box-shadow: var(--shadow-card);
  transition: border-color 180ms ease, box-shadow 180ms ease;
}
[data-testid="stTextArea"] textarea::placeholder, [data-testid="stTextInput"] input::placeholder { color: var(--placeholder) !important; }
[data-testid="stTextArea"] textarea:focus, [data-testid="stTextInput"] input:focus {
  border-color: var(--crimson) !important;
  box-shadow: 0 0 0 3px var(--ring) !important;
  outline: none !important;
}
[data-testid="stTextArea"] [data-baseweb="textarea"], [data-testid="stTextInput"] [data-baseweb="input"] {
  border: none !important;
  background: transparent !important;
}

/* --- Buttons ------------------------------------------------------------ */
[data-testid="stButton"] > button {
  border-radius: var(--radius-sm) !important;
  font-family: var(--font-sans) !important;
  font-size: 0.94rem !important;
  font-weight: 700 !important;
  padding: 0.62rem 1.4rem !important;
  transition: transform 180ms ease, box-shadow 180ms ease, background-color 180ms ease, border-color 180ms ease, color 180ms ease;
}
[data-testid="stButton"] > button p { font-weight: 700 !important; }
[data-testid="stButton"] > button[kind="primary"] {
  background: var(--crimson) !important;
  border: 1px solid var(--crimson) !important;
  color: #FFFFFF !important;
  box-shadow: 0 6px 16px rgba(200, 30, 58, 0.18);
}
[data-testid="stButton"] > button[kind="primary"] p { color: #FFFFFF !important; }
[data-testid="stButton"] > button[kind="primary"]:hover {
  background: var(--crimson-dark) !important;
  border-color: var(--crimson-dark) !important;
  transform: translateY(-1px);
  box-shadow: 0 10px 22px rgba(200, 30, 58, 0.26);
}
[data-testid="stButton"] > button[kind="primary"]:active { transform: translateY(0); box-shadow: 0 4px 10px rgba(200, 30, 58, 0.2); }
[data-testid="stButton"] > button[kind="secondary"] {
  background: var(--surface) !important;
  border: 1px solid var(--hairline) !important;
  color: var(--ink) !important;
}
[data-testid="stButton"] > button[kind="secondary"] p { color: var(--ink) !important; }
[data-testid="stButton"] > button[kind="secondary"]:hover {
  border-color: var(--hairline-strong) !important;
  color: var(--ink-strong) !important;
  transform: translateY(-1px);
  box-shadow: var(--shadow-card);
}

/* --- Sidebar ------------------------------------------------------------ */
section[data-testid="stSidebar"] { background: var(--surface) !important; border-right: 1px solid var(--hairline); }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.5rem; }
[data-testid="stSlider"] [role="slider"] { background-color: var(--crimson) !important; border-color: var(--crimson) !important; }
[data-testid="stSlider"] [data-testid="stTickBar"] { color: var(--muted) !important; }
[data-testid="stSlideContainer"] p, [data-testid="stSlider"] p { color: var(--slate) !important; }

/* --- Alerts and spinners ------------------------------------------------ */
[data-testid="stAlert"] {
  background: var(--emerald-tint) !important;
  border: 1px solid var(--emerald-border) !important;
  border-radius: var(--radius-sm) !important;
}
[data-testid="stAlert"] p, [data-testid="stAlert"] div { color: var(--ink) !important; }
[data-testid="stSidebarCollapseButton"] svg { color: var(--slate) !important; fill: var(--slate) !important; }
[data-testid="stSpinner"] { animation: tgBreathe 1.6s ease-in-out infinite; }
[data-testid="stSpinner"] p { color: var(--slate) !important; font-size: 0.9rem !important; }
[data-testid="stSpinner"] svg, [data-testid="stSpinner"] i { color: var(--crimson) !important; fill: var(--crimson) !important; }

/* --- TruthGuard components ---------------------------------------------- */
.tg-ui { font-family: var(--font-sans); color: var(--ink); }

.tg-ui .tg-header {
  display: flex; align-items: center; justify-content: space-between; gap: 16px;
  flex-wrap: wrap; padding: 12px 0 18px; border-bottom: 1px solid var(--hairline);
}
.tg-ui .tg-brand { display: flex; align-items: center; gap: 12px; }
.tg-ui .tg-mark {
  position: relative; width: 40px; height: 40px; border-radius: 12px;
  background: var(--brand-mark); flex: 0 0 auto;
  box-shadow: var(--shadow-mark);
  transition: transform 180ms ease, box-shadow 180ms ease;
}
.tg-ui .tg-mark::after {
  content: ""; position: absolute; inset: 0; border-radius: inherit;
  background: radial-gradient(120% 120% at 15% 10%, rgba(200, 30, 58, 0.92), transparent 62%);
}
.tg-ui .tg-mark::before {
  content: ""; position: absolute; z-index: 1; top: 13px; left: 14px;
  width: 13px; height: 7px; border-left: 2px solid #FFFFFF;
  border-bottom: 2px solid #FFFFFF; transform: rotate(-45deg);
}
.tg-ui .tg-wordmark { font-size: 1.18rem; font-weight: 800; letter-spacing: -0.015em; color: var(--navy); line-height: 1.3; }
.tg-ui .tg-tagline { font-size: 0.78rem; font-weight: 500; color: var(--muted); line-height: 1.4; }
.tg-ui .tg-project-pill {
  display: inline-flex; align-items: center; gap: 8px;
  font-size: 0.75rem; font-weight: 600; color: var(--slate);
  background: var(--surface); border: 1px solid var(--hairline); border-radius: 999px;
  padding: 7px 13px; box-shadow: var(--shadow-card);
}
.tg-ui .tg-pill-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--emerald); box-shadow: 0 0 0 3px var(--emerald-glow); }

.tg-ui .tg-hero { padding: clamp(20px, 3vw, 40px) 0 clamp(14px, 1.8vw, 22px); }
.tg-ui .tg-kicker {
  display: inline-block; font-family: var(--font-mono); font-size: 0.7rem;
  font-weight: 500; letter-spacing: 0.16em; text-transform: uppercase; color: var(--crimson);
}
.tg-ui .tg-hero h1 {
  font-family: var(--font-serif); font-size: clamp(1.62rem, 2.5vw, 2.6rem);
  font-weight: 600; line-height: 1.16; letter-spacing: -0.015em;
  color: var(--navy); margin: 12px 0 10px; max-width: 17em;
}
.tg-ui .tg-lede { margin: 0; max-width: 64ch; font-size: clamp(0.95rem, 0.5vw + 0.86rem, 1.06rem); line-height: 1.72; color: var(--slate); }

/* Status summary card */
.tg-ui .tg-status {
  position: relative; overflow: hidden;
  background: var(--surface); border: 1px solid var(--hairline);
  border-radius: var(--radius); padding: 22px 24px 20px 26px;
  box-shadow: var(--shadow-card); margin: 6px 0 2px;
  animation: tgFadeUp 320ms ease-out both;
}
.tg-ui .tg-status::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--slate); }
.tg-ui .tg-status.tg-fact::before { background: var(--crimson); }
.tg-ui .tg-status.tg-news::before { background: var(--emerald); }
.tg-ui .tg-status.tg-caution::before { background: var(--amber); }
.tg-ui .tg-status.tg-down::before { background: var(--slate); }
.tg-ui .tg-status-top { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }
.tg-ui .tg-badge {
  font-family: var(--font-mono); font-size: 0.68rem; font-weight: 500;
  letter-spacing: 0.08em; text-transform: uppercase; padding: 5px 9px;
  border-radius: 999px; background: var(--chip-bg); color: var(--slate); border: 1px solid var(--hairline);
}
.tg-ui .tg-fact .tg-badge { background: var(--crimson-tint); color: var(--rating-ink); border-color: var(--crimson-border); }
.tg-ui .tg-news .tg-badge { background: var(--emerald-tint); color: var(--emerald); border-color: var(--emerald-border); }
.tg-ui .tg-caution .tg-badge { background: var(--amber-tint); color: var(--warn-head); border-color: var(--amber-border); }
.tg-ui .tg-signal { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; color: var(--muted); }
.tg-ui .tg-cached-tag { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: var(--slate); background: var(--chip-bg); border-radius: 999px; padding: 4px 9px; }
.tg-ui .tg-status h2 { font-family: var(--font-serif); font-size: 1.42rem; font-weight: 600; line-height: 1.3; color: var(--ink-strong); margin: 0 0 6px; }
.tg-ui .tg-status-copy { font-size: 0.95rem; line-height: 1.65; color: var(--slate); margin: 0; }
.tg-ui .tg-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.tg-ui .tg-pill {
  display: inline-flex; align-items: baseline; gap: 8px;
  background: var(--canvas); border: 1px solid var(--hairline);
  border-radius: 8px; padding: 6px 10px; max-width: 100%;
}
.tg-ui .tg-pill-label { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); white-space: nowrap; }
.tg-ui .tg-pill-value { font-family: var(--font-mono); font-size: 0.8rem; color: var(--ink); word-break: break-word; }

/* Probability bars under the verdict */
.tg-ui .tg-prob { display: flex; flex-direction: column; gap: 7px; margin-top: 18px; max-width: 520px; }
.tg-ui .tg-prob-row { display: flex; align-items: center; gap: 10px; }
.tg-ui .tg-prob-label {
  flex: 0 0 auto; width: 46px;
  font-family: var(--font-mono); font-size: 0.66rem; letter-spacing: 0.08em;
  text-transform: uppercase; color: var(--muted);
}
.tg-ui .tg-prob-track { position: relative; flex: 1 1 auto; height: 6px; background: var(--hairline); border-radius: 999px; overflow: hidden; }
.tg-ui .tg-prob-fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; background: var(--crimson); }
.tg-ui .tg-prob-fill.tg-prob-real { background: var(--emerald); }
.tg-ui .tg-prob-value {
  flex: 0 0 auto; width: 48px; text-align: right;
  font-family: var(--font-mono); font-size: 0.74rem; color: var(--ink);
}

/* Words that moved the prediction */
.tg-ui .tg-words { display: flex; flex-wrap: wrap; gap: 8px; }
.tg-ui .tg-word {
  display: inline-flex; align-items: baseline; gap: 8px;
  background: var(--canvas); border: 1px solid var(--hairline);
  border-radius: 8px; padding: 6px 10px;
  font-family: var(--font-mono); font-size: 0.8rem; color: var(--ink); max-width: 100%;
}
.tg-ui .tg-word-text { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 18em; }
.tg-ui .tg-word-dir { font-size: 0.6rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; }
.tg-ui .tg-word-fake .tg-word-dir { color: var(--rating-ink); }
.tg-ui .tg-word-real .tg-word-dir { color: var(--emerald); }
.tg-ui .tg-word-bar { display: block; height: 2px; border-radius: 999px; background: var(--crimson); opacity: 0.35; }
.tg-ui .tg-word-real .tg-word-bar { background: var(--emerald); }

/* Sections */
.tg-ui .tg-section { margin-top: 30px; animation: tgFadeUp 280ms ease-out both; }
.tg-ui .tg-section-head {
  display: flex; align-items: baseline; justify-content: space-between; gap: 12px;
  padding-bottom: 10px; border-bottom: 1px solid var(--hairline); margin-bottom: 14px;
}
.tg-ui .tg-section-title { font-size: 1rem; font-weight: 700; letter-spacing: -0.01em; color: var(--ink-strong); }
.tg-ui .tg-section-count { font-family: var(--font-mono); font-size: 0.75rem; color: var(--muted); }

/* Cards */
.tg-ui .tg-stack { display: flex; flex-direction: column; gap: 12px; }
.tg-ui .tg-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, clamp(260px, 24vw, 320px)), 1fr)); gap: clamp(10px, 1vw, 16px); }
.tg-ui .tg-card {
  display: flex; flex-direction: column; gap: 8px;
  background: var(--surface); border: 1px solid var(--hairline);
  border-radius: 12px; padding: 18px 20px; box-shadow: var(--shadow-card);
  transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
  animation: tgFadeUp 280ms ease-out both;
}
.tg-ui .tg-card:hover { transform: translateY(-1px); box-shadow: var(--shadow-lift); border-color: var(--hairline-strong); }
.tg-ui .tg-card-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; background: none; }
.tg-ui .tg-meta { background: none; }
/* Verdict and outlet are set as labels, not filled tags: a filled box on this
   row reads as a stray block behind the badge and the publisher line. */
.tg-ui .tg-rating {
  display: inline-flex; align-items: center; gap: 7px;
  font-size: 0.7rem; font-weight: 800; letter-spacing: 0.09em; text-transform: uppercase;
  color: var(--rating-ink); flex: 0 0 auto; max-width: 15em;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.tg-ui .tg-rating::before {
  content: ""; width: 6px; height: 6px; border-radius: 50%;
  background: var(--crimson); flex: 0 0 auto;
}
.tg-ui .tg-source {
  display: inline-flex; align-items: center; gap: 7px;
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.01em; color: var(--navy);
  flex: 0 0 auto; max-width: 16em;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.tg-ui .tg-source::before {
  content: ""; width: 6px; height: 6px; border-radius: 50%;
  background: var(--slate); flex: 0 0 auto;
}
.tg-ui .tg-meta { font-family: var(--font-mono); font-size: 0.74rem; color: var(--muted); }
.tg-ui .tg-card-title { font-size: 1rem; font-weight: 700; line-height: 1.45; letter-spacing: -0.005em; color: var(--ink-strong); margin: 0; }
.tg-ui .tg-card-title a { color: var(--ink-strong); text-decoration: none; transition: color 180ms ease; }
.tg-ui .tg-card-title a:hover { color: var(--crimson-ink); }
.tg-ui .tg-claim { font-size: 0.95rem; line-height: 1.6; color: var(--slate); margin: 0; }
.tg-ui .tg-snippet { font-size: 0.87rem; line-height: 1.65; color: var(--muted); margin: 0; }
.tg-ui .tg-card-foot { margin-top: 2px; }
.tg-ui .tg-link {
  display: inline-flex; align-items: center; gap: 6px;
  font-size: 0.82rem; font-weight: 700; color: var(--crimson-ink);
  text-decoration: none; transition: color 180ms ease, gap 180ms ease;
}
.tg-ui .tg-link:hover { color: var(--crimson-dark); gap: 9px; text-decoration: underline; }

/* Notices and guidance */
.tg-ui .tg-notice {
  display: flex; gap: 10px; align-items: flex-start;
  background: var(--surface); border: 1px solid var(--hairline);
  border-left: 3px solid var(--amber); border-radius: 10px;
  padding: 11px 14px; font-size: 0.85rem; line-height: 1.6; color: var(--slate);
  animation: tgFadeUp 240ms ease-out both;
}
.tg-ui .tg-notice-error { border-left-color: var(--crimson); color: var(--crimson-ink); background: var(--crimson-tint); }
.tg-ui .tg-tips {
  margin-top: 22px; background: var(--amber-tint);
  border: 1px solid var(--amber-border); border-radius: 12px; padding: 18px 20px;
  animation: tgFadeUp 300ms ease-out both;
}
.tg-ui .tg-tips-neutral { background: var(--canvas); border-color: var(--hairline); }
.tg-ui .tg-tips-title { font-size: 0.93rem; font-weight: 700; color: var(--warn-head); margin: 0 0 8px; }
.tg-ui .tg-tips-neutral .tg-tips-title { color: var(--ink-strong); }
.tg-ui .tg-tips-list { margin: 0; padding-left: 18px; }
.tg-ui .tg-tips-list li { font-size: 0.87rem; line-height: 1.65; color: var(--warn-ink); margin-bottom: 5px; }
.tg-ui .tg-tips-neutral .tg-tips-list li { color: var(--slate); }
.tg-ui .tg-code { font-family: var(--font-mono); font-size: 0.8rem; background: var(--chip-bg); border: 1px solid var(--hairline); border-radius: 5px; padding: 1px 5px; color: var(--ink); }

/* Shimmer progress bar */
.tg-ui .tg-progress { height: 3px; width: 100%; background: var(--hairline); border-radius: 999px; overflow: hidden; margin: 4px 0 2px; }
.tg-ui .tg-progress span { display: block; height: 100%; width: 34%; background: linear-gradient(90deg, transparent, var(--crimson), transparent); animation: tgSlide 1.15s linear infinite; }

/* Empty state */
.tg-ui .tg-empty {
  border: 1px dashed var(--hairline-strong); border-radius: var(--radius);
  background: var(--surface); padding: 22px 24px; color: var(--slate);
  font-size: 0.92rem; line-height: 1.65;
}
.tg-ui .tg-empty strong { color: var(--ink-strong); }

/* Sidebar blocks */
.tg-ui .tg-side-head { padding: 4px 0 10px; }
.tg-ui .tg-side-title { font-size: 1.08rem; font-weight: 800; color: var(--navy); letter-spacing: -0.01em; }
.tg-ui .tg-side-sub { font-size: 0.78rem; color: var(--muted); font-weight: 500; }
.tg-ui .tg-side-label { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: var(--muted); padding: 4px 0 2px; }
.tg-ui .tg-divider { height: 1px; background: var(--hairline); margin: 14px 0 6px; }
.tg-ui .tg-info-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; padding: 5px 0; }
.tg-ui .tg-dot { width: 8px; height: 8px; border-radius: 50%; flex: 0 0 auto; }
.tg-ui .tg-dot-ok { background: var(--emerald); box-shadow: 0 0 0 3px var(--emerald-glow); }
.tg-ui .tg-dot-off { background: var(--dot-off); }
.tg-ui .tg-dot-warn { background: var(--amber); box-shadow: 0 0 0 3px var(--amber-glow); }
.tg-ui .tg-info-name { font-size: 0.84rem; font-weight: 600; color: var(--ink); }
.tg-ui .tg-info-state { font-family: var(--font-mono); font-size: 0.74rem; color: var(--muted); }

/* Footer */
.tg-ui .tg-footer { margin-top: 42px; padding-top: 18px; border-top: 1px solid var(--hairline); text-align: center; }
.tg-ui .tg-footer-brand { font-size: 0.83rem; font-weight: 700; color: var(--navy); }
.tg-ui .tg-footer-text { font-size: 0.8rem; line-height: 1.7; color: var(--slate); margin: 6px 0 0; max-width: 620px; margin-left: auto; margin-right: auto; }

/* --- Intro splash -------------------------------------------------------- */
/* Rendered once per page load, above the workspace, and never interactive. */
.tg-ui.tg-intro {
  position: fixed; inset: 0; z-index: 999995;
  display: grid; place-items: center;
  background: var(--canvas);
  pointer-events: none;
  animation: tgIntroOut 560ms cubic-bezier(0.4, 0, 0.2, 1) 2900ms forwards;
}
.tg-ui .tg-intro-stage {
  display: flex; flex-direction: column; align-items: center;
  gap: 14px; padding: 24px; text-align: center; max-width: 90vw;
  animation: tgStageOut 460ms ease 2820ms forwards;
}
.tg-ui .tg-intro-markwrap { position: relative; display: grid; place-items: center; }
.tg-ui .tg-intro-halo {
  position: absolute; width: 150px; height: 150px; border-radius: 50%;
  background: radial-gradient(closest-side, rgba(200, 30, 58, 0.34), rgba(200, 30, 58, 0) 72%);
  opacity: 0; animation: tgHalo 1000ms ease-out 140ms both;
}
.tg-ui .tg-intro-mark {
  position: relative; width: 76px; height: 76px; border-radius: 22px;
  background: var(--brand-mark);
  box-shadow: 0 18px 40px rgba(2, 6, 23, 0.24);
  animation: tgIntroMark 900ms cubic-bezier(0.22, 0.9, 0.28, 1.18) both;
}
.tg-ui .tg-intro-mark::after {
  content: ""; position: absolute; inset: 0; border-radius: inherit;
  background: radial-gradient(120% 120% at 15% 10%, rgba(200, 30, 58, 0.92), transparent 62%);
}
.tg-ui .tg-intro-mark::before {
  content: ""; position: absolute; z-index: 1; top: 25px; left: 26px;
  width: 24px; height: 13px; border-left: 3px solid #FFFFFF;
  border-bottom: 3px solid #FFFFFF; transform: rotate(-45deg);
}
.tg-ui .tg-intro-name {
  font-family: var(--font-sans); font-weight: 800; letter-spacing: -0.03em;
  font-size: clamp(1.85rem, 4.6vw, 2.7rem); line-height: 1.1; color: var(--navy);
}
.tg-ui .tg-intro-word, .tg-ui .tg-intro-slogan {
  display: inline-block; white-space: nowrap; clip-path: inset(0 100% 0 0);
}
.tg-ui .tg-intro-word { animation: tgType 760ms steps(10, end) 640ms forwards; }
.tg-ui .tg-intro-slogan { animation: tgType 900ms steps(38, end) 1900ms forwards; }
.tg-ui .tg-intro-caret {
  display: inline-block; width: 2px; height: 0.86em; margin-left: 7px;
  background: var(--crimson); vertical-align: -0.04em; opacity: 0;
  animation: tgCaret 520ms steps(1, end) 1400ms infinite;
}
.tg-ui .tg-intro-tagline {
  font-family: var(--font-serif); color: var(--slate);
  font-size: clamp(0.92rem, 1.5vw, 1.1rem); letter-spacing: 0.01em;
}
.tg-ui .tg-intro-rule {
  width: clamp(120px, 18vw, 190px); height: 2px; border-radius: 999px;
  background: var(--hairline); overflow: hidden; margin-top: 4px;
}
.tg-ui .tg-intro-rule span {
  display: block; height: 100%; width: 0; border-radius: inherit;
  background: var(--crimson);
  animation: tgRule 2600ms cubic-bezier(0.4, 0, 0.2, 1) 320ms forwards;
}

@keyframes tgIntroMark {
  0% { opacity: 0; transform: scale(0.62) translateY(12px); filter: blur(7px); }
  58% { opacity: 1; transform: scale(1.06) translateY(0); filter: blur(0); }
  100% { opacity: 1; transform: scale(1) translateY(0); filter: blur(0); }
}
@keyframes tgHalo {
  0% { opacity: 0; transform: scale(0.65); }
  45% { opacity: 0.9; }
  100% { opacity: 0; transform: scale(1.18); }
}
@keyframes tgType { from { clip-path: inset(0 100% 0 0); } to { clip-path: inset(0 0 0 0); } }
@keyframes tgCaret { 0%, 100% { opacity: 1; } 50% { opacity: 0; } }
@keyframes tgRule { to { width: 100%; } }
@keyframes tgStageOut { to { opacity: 0; transform: translateY(-8px); } }
@keyframes tgIntroOut { to { opacity: 0; visibility: hidden; } }

/* Motion */
@keyframes tgFadeUp { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
@keyframes tgSlide { 0% { transform: translateX(-110%); } 100% { transform: translateX(330%); } }
@keyframes tgBreathe { 0%, 100% { opacity: 0.78; } 50% { opacity: 1; } }

/* --- Responsive tuning: desktop / tablet / phone ------------------------- */

/* Large desktop: use the width, keep the measure comfortable */
@media (min-width: 1400px) {
  .tg-ui .tg-grid { grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); }
  .tg-ui .tg-status { padding: 24px 28px 22px 28px; }
  .tg-ui .tg-card { padding: 18px 18px; }
}

/* Tablet and small laptop: 768px - 1199px */
@media (max-width: 1199px) {
  .tg-ui .tg-hero { padding: 26px 0 16px; }
  .tg-ui .tg-hero h1 { max-width: 20em; }
  .tg-ui .tg-status { padding: 20px 20px 18px 22px; }
  .tg-ui .tg-section { margin-top: 26px; }
}

/* Narrow tablet / large phone: controls need to shrink before they wrap */
@media (max-width: 900px) {
  [data-testid="stButton"] > button { padding: 0.55rem 0.95rem !important; font-size: 0.88rem !important; }
  .tg-ui .tg-header { padding: 10px 0 14px; }
  .tg-ui .tg-pill { font-size: 0.69rem; }
}

/* Phone: single column, edge-to-edge, no horizontal overflow */
@media (max-width: 767px) {
  .tg-ui .tg-hero { padding: 18px 0 12px; }
  .tg-ui .tg-hero h1 { max-width: none; font-size: 1.64rem; }
  .tg-ui .tg-grid { grid-template-columns: 1fr; }
  .tg-ui .tg-header { flex-direction: column; align-items: flex-start; gap: 10px; }
  .tg-ui .tg-project-pill { align-self: flex-start; }
  .tg-ui .tg-status { padding: 18px 18px 16px 20px; }
  .tg-ui .tg-status h2 { font-size: 1.24rem; }
  .tg-ui .tg-card { padding: 16px 16px; }
  .tg-ui .tg-pill { width: 100%; }
  .tg-ui .tg-pill span { overflow-wrap: anywhere; }
  .tg-ui .tg-footer-text { max-width: none; }
}

@media (max-width: 420px) {
  .tg-ui .tg-wordmark { font-size: 1.06rem; }
  .tg-ui .tg-tagline { font-size: 0.7rem; }
  .tg-ui .tg-card-claim { font-size: 0.92rem; }
}

@media (prefers-reduced-motion: reduce) {
  .tg-ui, .tg-ui * { animation: none !important; transition: none !important; }
  [data-testid="stSpinner"] { animation: none !important; }
  .tg-ui .tg-progress span { animation: none !important; width: 100%; }
  /* the overlay is a pure animation: without motion it would only cover the app */
  .tg-ui.tg-intro { display: none !important; }
}
</style>
"""

# Every surface, border and ink above is a token, so dark mode is a straight
# reverse: light surfaces become deep navy, dark navy inks become white, and the
# crimson accent (buttons, links, bars) stays crimson in both modes.
# Values are (light, dark).

TOKENS = {
    "surface": ("#FFFFFF", "#0D1130"),
    "ink": ("#0F172A", "#F1F5F9"),
    "ink-strong": ("#0B132B", "#FFFFFF"),
    "navy": ("#0A0B3B", "#FFFFFF"),
    "slate": ("#475569", "#C3CCE3"),
    "muted": ("#64748B", "#94A3B8"),
    "hairline": ("#E2E8F0", "#24305C"),
    "hairline-strong": ("#CBD5E1", "#3B477A"),
    "canvas": ("#F8FAFC", "#05081C"),
    "chip-bg": ("#F1F5F9", "#171C42"),
    "placeholder": ("#94A3B8", "#6B7BA8"),
    "crimson": ("#C81E3A", "#C81E3A"),
    "crimson-dark": ("#A5152E", "#DC143C"),
    "crimson-ink": ("#C81E3A", "#FF6B84"),
    "crimson-tint": ("#FDF2F4", "#2A0C1A"),
    "crimson-border": ("#FBCFE8", "#5B1A2C"),
    "emerald": ("#0F766E", "#2DD4BF"),
    "emerald-tint": ("#F0FDFA", "#062720"),
    "emerald-border": ("#CCFBF1", "#14564B"),
    "emerald-glow": ("rgba(15, 118, 110, 0.14)", "rgba(45, 212, 191, 0.18)"),
    "amber": ("#B45309", "#FBBF24"),
    "amber-tint": ("#FFFBEB", "#291C05"),
    "amber-border": ("#FDE68A", "#4A3708"),
    "amber-glow": ("rgba(180, 83, 9, 0.12)", "rgba(251, 191, 36, 0.16)"),
    "warn-head": ("#92400E", "#FBBF24"),
    "warn-ink": ("#78350F", "#E8D3A0"),
    "rating-ink": ("#9F1239", "#FDA4B6"),
    "dot-off": ("#CBD5E1", "#3B477A"),
    "ring": ("rgba(200, 30, 58, 0.12)", "rgba(220, 20, 60, 0.28)"),
    "shadow-card": ("0 1px 2px rgba(15, 23, 42, 0.05)", "0 1px 2px rgba(0, 0, 0, 0.4)"),
    "shadow-lift": ("0 12px 26px rgba(15, 23, 42, 0.08)", "0 12px 26px rgba(0, 0, 0, 0.55)"),
    "shadow-mark": ("0 6px 14px rgba(10, 11, 59, 0.22)", "0 6px 16px rgba(0, 0, 0, 0.45)"),
    "brand-mark": ("#0A0B3B", "#1B2145"),
}


def build_css(mode: str) -> str:
    """Return the stylesheet with the tokens of the requested mode."""
    light, dark = 0, 1
    index = dark if mode == "Dark" else light
    lines = ["  --" + name + ": " + pair[index] + ";" for name, pair in TOKENS.items()]
    return CSS.replace("__TOKENS__", "\n".join(lines))



st.markdown(build_css(THEME), unsafe_allow_html=True)

PROGRESS_HTML = (
    '<div class="tg-ui"><div class="tg-progress"><span></span></div></div>'
)

INTRO_HTML = (
    '<div class="tg-ui tg-intro" aria-hidden="true">'
    '<div class="tg-intro-stage">'
    '<div class="tg-intro-markwrap">'
    '<div class="tg-intro-halo"></div>'
    '<div class="tg-intro-mark"></div>'
    "</div>"
    '<div class="tg-intro-name"><span class="tg-intro-word">TruthGuard</span>'
    '<span class="tg-intro-caret"></span></div>'
    '<div class="tg-intro-tagline">'
    '<span class="tg-intro-slogan">Machine Learning News Classifier</span>'
    "</div>"
    '<div class="tg-intro-rule"><span></span></div>'
    "</div></div>"
)

# --- Small helpers ---------------------------------------------------------

STATUS_STYLE = {
    STATUS_FAKE: "tg-fact",
    STATUS_REAL: "tg-news",
    STATUS_UNCERTAIN: "tg-caution",
    STATUS_NO_MODEL: "tg-down",
}


def escape(value: Any) -> str:
    """Escape text before it enters HTML."""
    return html.escape(str(value or ""), quote=True)


def truncate(value: str, limit: int = 240) -> str:
    """Cut a long text and add three dots."""
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def pill(label: str, value: str) -> str:
    """One small read-only metadata pill (label plus mono value)."""
    return (
        '<span class="tg-pill"><span class="tg-pill-label">'
        + escape(label)
        + '</span><span class="tg-pill-value">'
        + escape(value)
        + "</span></span>"
    )


def notice(message: str, error: bool = False) -> None:
    """Show one slim notice line under the workspace."""
    style = "tg-notice tg-notice-error" if error else "tg-notice"
    st.markdown(
        '<div class="tg-ui"><div class="' + style + '">' + escape(message) + "</div></div>",
        unsafe_allow_html=True,
    )

# --- Static copy for the guidance panels -----------------------------------

EMPTY_HTML = (
    '<div class="tg-ui"><div class="tg-empty">'
    "<strong>Nothing checked yet.</strong> Paste a news article above and press "
    "<strong>Check Article</strong>. The label, the confidence, the words that "
    "moved the model and the closest training articles appear here."
    "</div></div>"
)

UNVERIFIED_TIPS_HTML = (
    '<div class="tg-ui"><div class="tg-tips">'
    '<p class="tg-tips-title">Low confidence: what to try next</p>'
    '<ul class="tg-tips-list">'
    "<li>Paste a longer text. A full article works better than one sentence.</li>"
    "<li>The model learned from politics and world news from 2016 and 2017. A "
    "story about a new topic can look unusual to it.</li>"
    "<li>A low confidence is not proof that the story is true.</li>"
    "<li>Read the original article and check a professional fact-check website.</li>"
    "</ul></div></div>"
)

SETUP_TIPS_HTML = (
    '<div class="tg-ui"><div class="tg-tips tg-tips-neutral">'
    '<p class="tg-tips-title">How to train the model</p>'
    '<ul class="tg-tips-list">'
    '<li>Check that <span class="tg-code">data/raw/True.csv</span> and '
    '<span class="tg-code">data/raw/Fake.csv</span> are in the project.</li>'
    '<li>Run <span class="tg-code">python -m src.preprocess</span> to clean and split the data.</li>'
    '<li>Run <span class="tg-code">python -m src.features</span> to build the TF-IDF features.</li>'
    '<li>Run <span class="tg-code">python -m src.train_classical</span> to train the models.</li>'
    '<li>Reload this page after the training file is written.</li>'
    "</ul></div></div>"
)

# --- Sidebar: model and controls --------------------------------------------


def render_sidebar() -> tuple:
    """Draw the control sidebar and return the model key and the keyword count."""
    names = model_names()
    ready = [key for key in names if model_metrics(key)]

    with st.sidebar:
        st.markdown(
            '<div class="tg-ui"><div class="tg-side-head">'
            '<div class="tg-side-title">TruthGuard</div>'
            '<div class="tg-side-sub">News article classifier</div>'
            "</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="tg-ui"><div class="tg-side-label">Appearance</div></div>',
            unsafe_allow_html=True,
        )
        st.radio(
            "Appearance",
            ("Light", "Dark"),
            key="theme_mode",
            horizontal=True,
            label_visibility="collapsed",
        )

        st.markdown('<div class="tg-ui"><div class="tg-divider"></div></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="tg-ui"><div class="tg-side-label">Model</div></div>',
            unsafe_allow_html=True,
        )

        model_key = default_model_key()
        if ready:
            labels = [names[key] for key in ready]
            current = names.get(model_key, labels[0])
            if current not in labels:
                current = labels[0]
            chosen = st.radio(
                "Model",
                labels,
                index=labels.index(current),
                key="model_choice",
                label_visibility="collapsed",
            )
            model_key = ready[labels.index(chosen)]

            score = model_metrics(model_key).get("accuracy", 0.0)
            summary = dataset_summary()
            st.caption(
                "Test accuracy " + str(round(score * 100, 1)) + "% on "
                + format(summary["test"], ",") + " articles that were not used in training."
            )
        else:
            st.caption("No trained model found in the models folder yet.")

        st.markdown('<div class="tg-ui"><div class="tg-divider"></div></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="tg-ui"><div class="tg-side-label">Analysis</div></div>',
            unsafe_allow_html=True,
        )

        top_keywords = st.slider("Top keywords to show", min_value=3, max_value=10, value=6)

        if st.button("Clear session cache", use_container_width=True):
            removed = clear_cache()
            st.session_state.pop("result", None)
            st.session_state.pop("error", None)
            st.success("Cache cleared: " + str(removed) + " saved answer(s) removed.")

        st.caption("An answer is saved for 30 minutes. Saved now: " + str(cache_size()) + ".")

        summary = dataset_summary()
        if summary["train"]:
            st.markdown('<div class="tg-ui"><div class="tg-divider"></div></div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="tg-ui"><div class="tg-side-label">Training data</div>'
                '<div class="tg-info-row"><span class="tg-dot tg-dot-ok"></span>'
                '<span class="tg-info-name">ISOT dataset</span>'
                '<span class="tg-info-state">' + escape(format(summary["train"], ",")) + " articles</span></div>"
                '<div class="tg-info-row"><span class="tg-dot tg-dot-ok"></span>'
                '<span class="tg-info-name">Features</span>'
                '<span class="tg-info-state">' + escape(format(summary["vocabulary"], ",")) + " words</span></div>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.caption("Last training: " + (summary["trained_at"] or "unknown") + ".")

    return model_key, top_keywords


# --- Intro splash -----------------------------------------------------------


def render_intro() -> None:
    """Play the entrance sequence once per page load.

    ``st.session_state`` lives as long as the browser session, so the overlay is
    emitted on the first script run only: a reload starts a new session and plays
    it again, while every widget rerun (Verify, theme switch, slider) leaves it
    out. The overlay is CSS-only and ``pointer-events: none``, so it can never
    block or cancel an interaction, and reduced-motion users never see it.
    """
    if st.session_state.get("intro_played"):
        return
    st.session_state["intro_played"] = True
    st.markdown(INTRO_HTML, unsafe_allow_html=True)

# --- Header and hero --------------------------------------------------------


def render_header() -> None:
    """Draw the editorial brand bar."""
    st.markdown(
        '<div class="tg-ui"><div class="tg-header">'
        '<div class="tg-brand"><div class="tg-mark"></div>'
        '<div><div class="tg-wordmark">TruthGuard</div>'
        '<div class="tg-tagline">Machine Learning News Classifier</div></div></div>'
        '<div class="tg-project-pill"><span class="tg-pill-dot"></span>'
        "INFO 445 &middot; AI Systems Project</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    """Draw the headline and the short explanation."""
    st.markdown(
        '<div class="tg-ui"><div class="tg-hero">'
        '<span class="tg-kicker">Trained model &middot; TF-IDF &middot; scikit-learn</span>'
        "<h1>Paste a news article and see if the model reads it as real or fake</h1>"
        '<p class="tg-lede">The model learned from 38,825 real and fake articles of the '
        "ISOT dataset. It reads the words and the writing style of your text, then shows "
        "the label, the confidence, the words that moved the decision and the closest "
        "training articles.</p>"
        "</div></div>",
        unsafe_allow_html=True,
    )


# --- Result renderers -------------------------------------------------------


def render_status(result: PredictionResult) -> None:
    """Draw the verdict card with the confidence and the two probabilities."""
    tone = STATUS_STYLE.get(result.status, "tg-down")

    top: List[str] = ['<span class="tg-badge">' + escape(result.label) + "</span>"]
    top.append(
        '<span class="tg-signal">Confidence: ' + escape(result.confidence_label)
        + " &middot; " + str(round(result.confidence * 100, 1)) + "%</span>"
    )
    if result.cached:
        top.append('<span class="tg-cached-tag">cached answer</span>')

    if result.status == STATUS_UNCERTAIN:
        headline = "The model is not sure about this text"
    elif result.label == "FAKE":
        headline = "The model reads this article as fake news"
    else:
        headline = "The model reads this article as real news"

    fake_pct = round(result.probabilities.get("FAKE", 0.0) * 100, 1)
    real_pct = round(result.probabilities.get("REAL", 0.0) * 100, 1)
    bars = (
        '<div class="tg-prob">'
        '<div class="tg-prob-row"><span class="tg-prob-label">Fake</span>'
        '<span class="tg-prob-track"><span class="tg-prob-fill" style="width:'
        + str(fake_pct) + '%"></span></span>'
        '<span class="tg-prob-value">' + str(fake_pct) + '%</span></div>'
        '<div class="tg-prob-row"><span class="tg-prob-label">Real</span>'
        '<span class="tg-prob-track"><span class="tg-prob-fill tg-prob-real" style="width:'
        + str(real_pct) + '%"></span></span>'
        '<span class="tg-prob-value">' + str(real_pct) + "%</span></div>"
        "</div>"
    )

    pills = [
        pill("Model", result.model_name),
        pill("Words", str(result.word_count)),
        pill("Characters", str(result.char_count)),
    ]

    st.markdown(
        '<div class="tg-ui"><div class="tg-status ' + tone + '">'
        '<div class="tg-status-top">' + "".join(top) + "</div>"
        "<h2>" + escape(headline) + "</h2>"
        '<p class="tg-status-copy">' + escape(result.summary) + "</p>"
        + bars
        + '<div class="tg-pills">' + "".join(pills) + "</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )


def render_keywords(items: List[Keyword]) -> None:
    """Draw the words that pushed the model, one chip per word."""
    chips: List[str] = []
    for item in items:
        tone = "tg-word-real" if item.direction == "REAL" else "tg-word-fake"
        chips.append(
            '<span class="tg-word ' + tone + '">'
            '<span class="tg-word-text">' + escape(item.word) + "</span>"
            '<span class="tg-word-dir">' + escape(item.direction) + "</span></span>"
        )

    st.markdown(
        '<div class="tg-ui"><div class="tg-section">'
        '<div class="tg-section-head"><span class="tg-section-title">Words that moved the model</span>'
        '<span class="tg-section-count">' + str(len(items)) + "</span></div>"
        '<p class="tg-snippet">A word marked <strong>FAKE</strong> or <strong>REAL</strong> '
        "pushed the answer to that side. These words appear in many articles, so read them "
        "as a hint about the style, not as a proof that the story is true or false.</p>"
        '<div class="tg-words">' + "".join(chips) + "</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )


def render_similar(items: List[SimilarArticle]) -> None:
    """Draw the training articles that are closest to the input."""
    cards: List[str] = []
    for index, item in enumerate(items):
        if item.label == "FAKE":
            tag = '<span class="tg-rating">Fake</span>'
        else:
            tag = '<span class="tg-source">Real</span>'

        head = [
            tag,
            '<span class="tg-meta">Similarity ' + str(round(item.score * 100, 1)) + "%</span>",
        ]
        parts = [
            '<div class="tg-card" style="animation-delay:' + str(min(index * 65, 320)) + 'ms">',
            '<div class="tg-card-head">' + "".join(head) + "</div>",
            '<p class="tg-snippet">' + escape(truncate(item.excerpt, 230)) + "</p>",
            "</div>",
        ]
        cards.append("".join(parts))

    st.markdown(
        '<div class="tg-ui"><div class="tg-section">'
        '<div class="tg-section-head"><span class="tg-section-title">Closest training articles</span>'
        '<span class="tg-section-count">' + str(len(items)) + "</span></div>"
        '<div class="tg-grid">' + "".join(cards) + "</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )


def render_guidance(result: PredictionResult) -> None:
    """Draw the next-step panel for an unsure answer or a missing model."""
    if result.status == STATUS_UNCERTAIN:
        st.markdown(UNVERIFIED_TIPS_HTML, unsafe_allow_html=True)
    elif result.status == STATUS_NO_MODEL:
        st.markdown(SETUP_TIPS_HTML, unsafe_allow_html=True)


def render_footer() -> None:
    """Draw the disclaimer footer."""
    st.markdown(
        '<div class="tg-ui"><div class="tg-footer">'
        '<div class="tg-footer-brand">TruthGuard &middot; INFO 445 &middot; AI Systems Project</div>'
        '<p class="tg-footer-text">' + escape(DISCLAIMER) + "</p>"
        "</div></div>",
        unsafe_allow_html=True,
    )


def clear_workspace() -> None:
    """Reset the input and remove the last answer (button callback)."""
    st.session_state["claim_text"] = ""
    st.session_state.pop("last_sample", None)
    st.session_state.pop("result", None)
    st.session_state.pop("error", None)


# --- Page body --------------------------------------------------------------

model_key, top_keywords = render_sidebar()
render_intro()
render_header()
render_hero()

SAMPLES_FILE = ROOT / "data" / "processed" / "samples.json"


def load_samples() -> List[dict]:
    """Read the example articles from data/processed/samples.json."""
    try:
        with open(SAMPLES_FILE, encoding="utf-8") as handle:
            items = json.load(handle)
    except (OSError, ValueError):
        return []
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict) and item.get("text")]


samples = load_samples()
if samples:
    sample_names = ["None"] + [str(item.get("name", "Example")) for item in samples]
    picked = st.selectbox(
        "Load an example article from the test set (optional)",
        sample_names,
        key="sample_pick",
    )
    if picked != "None" and st.session_state.get("last_sample") != picked:
        st.session_state["last_sample"] = picked
        for item in samples:
            if str(item.get("name", "Example")) == picked:
                st.session_state["claim_text"] = item["text"]
                break

user_text = st.text_area(
    "News article or headline",
    height=172,
    key="claim_text",
    placeholder="Paste the whole article here. A full article gives a better answer than one short sentence.",
)

action_left, action_right, _spacer = st.columns([1.15, 0.95, 4.9])
with action_left:
    check_clicked = st.button("Check Article", type="primary", use_container_width=True)
with action_right:
    st.button("Clear", type="secondary", use_container_width=True, on_click=clear_workspace)

progress_slot = st.empty()

if check_clicked:
    st.session_state.pop("error", None)
    if not is_ready():
        st.session_state.pop("result", None)
        st.session_state["error"] = (
            "The trained model is not in the models folder yet. "
            "Follow the training steps and reload the page."
        )
    else:
        progress_slot.markdown(PROGRESS_HTML, unsafe_allow_html=True)
        try:
            with st.spinner("Reading the article with " + model_names().get(model_key, model_key) + " ..."):
                st.session_state["result"] = predict_article(
                    user_text,
                    model_key=model_key,
                    top_keywords=top_keywords,
                )
        except ValueError as exc:
            st.session_state.pop("result", None)
            st.session_state["error"] = str(exc)
        except Exception:
            traceback.print_exc()
            st.session_state.pop("result", None)
            st.session_state["error"] = "Something went wrong. Please try again."
        finally:
            progress_slot.empty()

error_message = st.session_state.get("error")
if error_message:
    notice(error_message, error=True)

stored_result: Optional[PredictionResult] = st.session_state.get("result")
if stored_result is not None:
    render_status(stored_result)
    if stored_result.warning:
        notice(stored_result.warning)
    if stored_result.keywords:
        render_keywords(stored_result.keywords)
    if stored_result.similar:
        render_similar(stored_result.similar)
    if stored_result.status == STATUS_UNCERTAIN:
        render_guidance(stored_result)
elif not error_message:
    st.markdown(EMPTY_HTML, unsafe_allow_html=True)
    if not is_ready():
        st.markdown(SETUP_TIPS_HTML, unsafe_allow_html=True)

render_footer()
