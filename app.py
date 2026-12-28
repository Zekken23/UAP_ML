from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import streamlit.components.v1 as components

from src.config import (
    ARTIFACTS_DIR,
    BRAZIL_STATES,
    CATEGORICAL_FEATURES,
    FEATURES,
    METADATA_PATH,
    METRICS_PATH,
    MLP_MODEL_PATH,
    PREPROCESSOR_PATH,
    SHAP_IMPORTANCE_PATH,
    XGB_MODEL_PATH,
)


# -----------------------------------------------------------------------------
# Page setup and design system
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
LOGO_PATH = APP_DIR / "assets" / "olist_logo.png"  # Optional: add your own logo here.

st.set_page_config(
    page_title="Olist • Delivery Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_ITEMS = [
    "Overview",
    "Prediction Studio",
    "Model Comparison",
    "SHAP Explainability",
    "Project Guide",
]

CUSTOM_CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');
:root {
  --ink: #111a31;
  --muted: #77839b;
  --line: #dbe5f4;
  --blue: #5574f7;
  --violet: #8b5cf6;
  --mint: #38d6b0;
  --surface: #ffffff;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
html, body { background: #eaf1fb; }
.stApp {
  background:
    radial-gradient(circle at 80% 4%, rgba(139, 122, 255, .12), transparent 30rem),
    radial-gradient(circle at 8% 42%, rgba(86, 200, 190, .10), transparent 28rem),
    radial-gradient(circle at 60% 95%, rgba(120, 160, 255, .10), transparent 30rem),
    linear-gradient(160deg, #edf3fc 0%, #e8f0fb 55%, #e6f2f5 100%);
  color: var(--ink);
}
[data-testid="stAppViewContainer"] { background: transparent !important; }
[data-testid="stMain"] { position: relative; z-index: 1; }
/* Animated background canvas injected by JavaScript. */
#olist-bg-canvas { position: fixed; inset: 0; width: 100vw; height: 100vh; z-index: 0; pointer-events: none; display: block; }
#MainMenu, footer { visibility: hidden; }
/* Keep Streamlit's native header visible: it contains the sidebar burger control. */
header[data-testid="stHeader"] {
  visibility: visible !important; display: flex !important; height: 3rem !important;
  background: transparent !important; backdrop-filter: none !important; -webkit-backdrop-filter: none !important;
  border-bottom: 0 !important;
}
header[data-testid="stHeader"] [data-testid="stToolbar"] { visibility: visible !important; background: transparent !important; }
/* Hide the Deploy button and menu so they never cover page text. */
[data-testid="stAppDeployButton"], [data-testid="stToolbarActions"], #MainMenu { display: none !important; }
/* Style both collapse and expand controls across Streamlit versions. */
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
  display: flex !important; visibility: visible !important; opacity: 1 !important;
  z-index: 1002 !important;
}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button,
button[data-testid="stSidebarCollapseButton"],
button[data-testid="stSidebarCollapsedControl"] {
  position: relative !important; display: flex !important; align-items: center !important;
  justify-content: center !important; visibility: visible !important; opacity: 1 !important;
  min-width: 38px !important; min-height: 38px !important;
  color: #40527b !important; background: rgba(255,255,255,.96) !important;
  border: 1px solid #dfe6f3 !important; border-radius: 11px !important;
  box-shadow: 0 5px 16px rgba(25,40,80,.10) !important;
  transition: transform .2s ease, box-shadow .2s ease, background .2s ease !important;
}
/* Turn Streamlit's tiny chevron into a clear three-line burger icon. */
[data-testid="stSidebarCollapseButton"] button svg,
[data-testid="stSidebarCollapsedControl"] button svg,
[data-testid="collapsedControl"] button svg { display: none !important; }
[data-testid="stSidebarCollapseButton"] button::before,
[data-testid="stSidebarCollapsedControl"] button::before,
[data-testid="collapsedControl"] button::before,
button[data-testid="stSidebarCollapseButton"]::before,
button[data-testid="stSidebarCollapsedControl"]::before {
  content: ""; width: 17px; height: 2px; border-radius: 3px;
  background: currentColor; box-shadow: 0 -6px currentColor, 0 6px currentColor;
  display: block; position: absolute;
}
[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stSidebarCollapsedControl"] button:hover,
[data-testid="collapsedControl"] button:hover,
button[data-testid="stSidebarCollapseButton"]:hover,
button[data-testid="stSidebarCollapsedControl"]:hover {
  transform: translateY(-1px) scale(1.04); background: #fff !important;
  box-shadow: 0 8px 20px rgba(25,40,80,.15) !important;
}
.block-container { padding-top: 3.5rem !important; padding-bottom: 3rem; max-width: 1500px; }
[data-testid="stSidebar"] {
  background: linear-gradient(165deg, #10182f 0%, #172440 58%, #202c4b 100%);
  border-right: 1px solid rgba(255,255,255,.06);
  box-shadow: 12px 0 38px rgba(14,24,48,.08);
}
[data-testid="stSidebar"] * { color: #e9eefb; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #9eabc7; }
[data-testid="stSidebar"] .stRadio > label { display:none; }
[data-testid="stSidebar"] div[role="radiogroup"] { gap: 7px; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
  background: transparent; border: 1px solid transparent; border-radius: 12px;
  padding: 10px 12px; transition: all .22s cubic-bezier(.2,.8,.2,1); width: 100%;
  position: relative; overflow: hidden;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
  background: rgba(255,255,255,.085); border-color: rgba(255,255,255,.12);
  transform: translateX(3px);
}
[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] {
  background: linear-gradient(100deg, rgba(85,116,247,.32), rgba(139,92,246,.23));
  border-color: rgba(134,153,255,.38); box-shadow: inset 3px 0 #7d94ff, 0 8px 22px rgba(4,10,30,.13);
  animation: navPop .38s cubic-bezier(.2,.8,.2,1) both;
}
[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"]::after {
  content:""; position:absolute; inset:0; pointer-events:none;
  background:linear-gradient(100deg, transparent 20%, rgba(190,205,255,.28) 50%, transparent 80%);
  transform:translateX(-110%); animation: navShine .7s ease .05s both;
}
[data-testid="stSidebar"] div[role="radiogroup"] label p { color: #eaf0ff !important; font-weight: 600; }
/* Prediction settings: readable controls on the dark sidebar (Streamlit 1.69 react-aria selectbox). */
[data-testid="stSidebar"] [data-testid="stSelectbox"] label p,
[data-testid="stSidebar"] [data-testid="stSlider"] label p { color:#d5def2 !important; }
[data-testid="stSidebar"] .react-aria-ComboBox > div[role="group"] {
  background:#f4f8ff !important; border:1px solid rgba(168,190,255,.55) !important;
  border-radius:11px !important; min-height:40px; box-shadow:0 6px 16px rgba(4,10,30,.22);
}
[data-testid="stSidebar"] .react-aria-ComboBox > div[role="group"]:hover { border-color:#9db2ff !important; }
[data-testid="stSidebar"] .react-aria-ComboBox input {
  color:#111a31 !important; -webkit-text-fill-color:#111a31 !important; font-weight:700 !important;
}
[data-testid="stSidebar"] .react-aria-ComboBox button { color:#475571 !important; }
[data-testid="stSidebar"] .react-aria-ComboBox svg { fill:#475571 !important; color:#475571 !important; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
  background:#f4f8ff !important; border:1px solid rgba(168,190,255,.55) !important; border-radius:11px !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] { padding-top: 8px; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.12); }
[data-testid="stMetric"] {
  background: linear-gradient(160deg, #ffffff 0%, #f4f9ff 100%); border: 1px solid var(--line); padding: 17px 18px;
  border-radius: 18px; box-shadow: 0 8px 24px rgba(25,50,95,.05);
}
/* Calmer inputs and selects in the main workspace. */
.react-aria-ComboBox > div[role="group"] {
  background: #f1f6fe !important; border: 1px solid #d3e0f2 !important; border-radius: 12px !important;
}
.react-aria-ComboBox > div[role="group"]:hover { border-color: #b9cdf0 !important; }
.react-aria-ComboBox input { color: #172440 !important; -webkit-text-fill-color: #172440 !important; }
.react-aria-ComboBox button { color: #4b5a76 !important; }
.react-aria-ComboBox svg { fill: #4b5a76 !important; color: #4b5a76 !important; }
[data-testid="stNumberInputContainer"] {
  background: #f1f6fe !important; border: 1px solid #d3e0f2 !important; border-radius: 12px !important;
}
[data-testid="stNumberInputField"] {
  color: #172440 !important; -webkit-text-fill-color: #172440 !important; background: transparent !important;
}
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] { color: #4b5a76 !important; }
[data-testid="stNumberInputStepDown"] svg, [data-testid="stNumberInputStepUp"] svg { fill: #4b5a76 !important; color: #4b5a76 !important; }
[data-testid="stTextInput"] input { color: #172440 !important; -webkit-text-fill-color: #172440 !important; }
[data-testid="stMetricLabel"] p { color: #77839b !important; font-size: .78rem !important; font-weight: 600 !important; }
[data-testid="stMetricValue"] { color: #18233d !important; font-family: 'Manrope', sans-serif; font-weight: 800; }
[data-testid="stMetricDelta"] { font-size: .76rem !important; }
.stButton > button, .stFormSubmitButton > button {
  position:relative; overflow:hidden; border: 0; border-radius: 12px; min-height: 44px; font-weight: 700;
  background: linear-gradient(105deg, #5574f7 0%, #715ff2 48%, #38bfa8 110%); background-size: 180% 180%;
  color: #fff; box-shadow: 0 9px 20px rgba(85,116,247,.22);
  transition: transform .22s ease, box-shadow .22s ease, background-position .5s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
  color: #fff; transform: translateY(-2px); background-position: 100% 50%;
  box-shadow: 0 15px 28px rgba(85,116,247,.30);
}
.stButton > button::after, .stFormSubmitButton > button::after {
  content:""; position:absolute; top:-120%; left:-35%; width:24%; height:340%;
  transform:rotate(24deg); background:rgba(255,255,255,.22); transition:left .55s ease;
}
.stButton > button:hover::after, .stFormSubmitButton > button:hover::after { left:125%; }
.stButton > button:focus, .stFormSubmitButton > button:focus { color:#fff; }
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"], [data-testid="stDateInput"] input {
  border-radius: 11px !important;
}
[data-testid="stExpander"] {
  border: 1px solid #dbe6f5; border-radius: 14px; background: rgba(247,251,255,.9);
}
[data-testid="stForm"] {
  border: 1px solid #d9e5f5;
  background: linear-gradient(165deg, rgba(251,253,255,.94) 0%, rgba(236,244,253,.90) 100%);
  border-radius: 22px; padding: 22px; box-shadow: 0 14px 36px rgba(35,60,110,.07);
}
hr { border-color: var(--line); }
.section-kicker { color:#7885a1; font-size:.70rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; margin-bottom:5px; }
.section-title { color:#17223b; font-family:'Manrope',sans-serif; font-size:1.35rem; line-height:1.3; font-weight:800; margin:0; }
.section-subtitle { color:#7c879e; font-size:.88rem; margin-top:5px; margin-bottom:16px; }
.hero {
  position:relative; isolation:isolate; overflow:hidden; padding:30px 32px; border-radius:24px; color:#fff;
  background: linear-gradient(112deg, #111a31 0%, #273b73 54%, #6557c8 100%);
  background-size: 180% 180%; animation: heroGradient 14s ease-in-out infinite alternate;
  box-shadow: 0 20px 48px rgba(28,42,88,.19); margin-bottom:22px;
}
.hero:before { content:''; position:absolute; width:330px; height:330px; border-radius:50%;
  right:7%; top:-220px; border:1px solid rgba(255,255,255,.18); box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025);
  animation: orbitFloat 11s ease-in-out infinite; }
.hero:after { content:''; position:absolute; width:220px; height:220px; border-radius:50%;
  right:-45px; bottom:-170px; background:rgba(56,214,176,.22); filter:blur(3px);
  animation: glowFloat 8s ease-in-out infinite alternate; }
.hero-orb { position:absolute; border-radius:50%; pointer-events:none; z-index:0; will-change:transform; }
.hero-orb.orb-1 {
  width:300px; height:300px; left:-110px; top:-150px;
  background:radial-gradient(circle at 35% 35%, rgba(167,139,250,.55), rgba(124,92,246,.22) 55%, transparent 72%);
  animation: orbDriftA 17s ease-in-out infinite alternate;
}
.hero-orb.orb-2 {
  width:120px; height:120px; right:26%; bottom:-70px;
  background:radial-gradient(circle at 40% 40%, rgba(196,181,253,.55), rgba(124,92,246,.20) 60%, transparent 75%);
  animation: orbDriftB 13s ease-in-out infinite alternate;
}
.hero-orb.orb-3 {
  width:190px; height:190px; right:5%; top:38%;
  background:transparent; border:1px solid rgba(196,181,253,.28);
  box-shadow:0 0 0 22px rgba(147,120,255,.06), 0 0 0 46px rgba(147,120,255,.04);
  animation: orbDriftC 19s ease-in-out infinite alternate;
}
.hero-orb.orb-4 {
  width:64px; height:64px; left:44%; top:14%;
  background:radial-gradient(circle at 35% 35%, rgba(221,214,254,.75), rgba(139,92,246,.35) 60%, transparent 78%);
  opacity:.8;
  animation: orbDriftD 11s ease-in-out infinite alternate;
}
.hero-inner { position:relative; z-index:1; animation: fadeUp .65s cubic-bezier(.2,.8,.2,1) both; }
.hero-eyebrow { color:#b9c8ff; font-size:.72rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase; margin-bottom:12px; }
.hero-title { color:#fff; font-family:'Manrope',sans-serif; font-size:clamp(1.8rem,3vw,2.65rem); font-weight:800; line-height:1.12; letter-spacing:-.04em; margin:0; }
.hero-copy { color:#d4dcf5; font-size:.93rem; max-width:700px; line-height:1.65; margin-top:12px; }
.hero-chip { display:inline-flex; align-items:center; gap:7px; padding:7px 11px; margin-top:18px;
  border-radius:999px; border:1px solid rgba(255,255,255,.17); background:rgba(255,255,255,.09);
  color:#e8edff; font-size:.72rem; font-weight:700; }
.pulse { width:7px; height:7px; border-radius:50%; background:#53e0bd; box-shadow:0 0 0 4px rgba(83,224,189,.13); }
.panel { background:linear-gradient(160deg, #ffffff 0%, #f4f9ff 100%); border:1px solid var(--line); border-radius:18px; padding:19px 20px;
  box-shadow:0 10px 26px rgba(35,60,110,.06); height:100%;
  transition:transform .24s ease, box-shadow .24s ease, border-color .24s ease; }
.panel:hover { transform:translateY(-4px); border-color:#d8e0fa; box-shadow:0 17px 36px rgba(36,54,106,.09); }
.panel-label { color:#7d89a1; font-size:.74rem; font-weight:700; margin-bottom:8px; }
.panel-value { color:#192541; font-family:'Manrope',sans-serif; font-weight:800; font-size:1.7rem; letter-spacing:-.04em; }
.panel-note { color:#8b95a9; font-size:.75rem; margin-top:5px; }
.panel-icon { width:36px; height:36px; border-radius:11px; display:flex; align-items:center; justify-content:center; font-size:1.05rem; margin-bottom:13px; }
.soft-blue { background:#edf1ff; color:#5574f7; }
.soft-mint { background:#e8fbf5; color:#159e7d; }
.soft-violet { background:#f2edff; color:#805cf2; }
.soft-amber { background:#fff5e6; color:#d18a24; }
.info-strip { border:1px solid #e5eaff; background:linear-gradient(100deg,#f4f6ff,#f7f4ff);
  color:#4e5b7a; padding:13px 16px; border-radius:13px; font-size:.82rem; line-height:1.6; }
.result-card { border-radius:20px; padding:22px 24px; color:#fff; position:relative; overflow:hidden;
  background:linear-gradient(115deg,#1a2848,#324b91 62%,#705bd1); box-shadow:0 15px 35px rgba(43,62,126,.19); }
.result-card.success { background:linear-gradient(115deg,#123e3a,#147a6a 65%,#2ba98e); }
.result-card.danger { background:linear-gradient(115deg,#48243d,#9a3c63 65%,#d46d73); }
.result-kicker { color:rgba(255,255,255,.74); font-size:.72rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; }
.result-number { font-family:'Manrope',sans-serif; font-size:2.65rem; font-weight:800; line-height:1.2; margin:7px 0; }
.result-caption { color:rgba(255,255,255,.78); font-size:.83rem; }
.badge-inline { display:inline-block; border:1px solid rgba(255,255,255,.25); background:rgba(255,255,255,.12);
  border-radius:999px; padding:5px 10px; font-size:.72rem; font-weight:700; color:#fff; margin-top:12px; }
.step-card { border:1px solid var(--line); border-radius:15px; padding:16px; background:linear-gradient(160deg, #ffffff 0%, #f4f9ff 100%); height:100%;
  transition:transform .24s ease, box-shadow .24s ease, border-color .24s ease; }
.step-card:hover { transform:translateY(-4px); border-color:#d8e0fa; box-shadow:0 14px 30px rgba(36,54,106,.08); }
.step-number { width:28px; height:28px; display:flex; justify-content:center; align-items:center; border-radius:9px;
  background:#edf1ff; color:#5574f7; font-size:.8rem; font-weight:800; margin-bottom:10px; }
.step-title { color:#1b2742; font-weight:800; font-size:.9rem; margin-bottom:5px; }
.step-copy { color:#808ba1; font-size:.78rem; line-height:1.55; }
.footer { text-align:center; color:#a0a9ba; font-size:.72rem; padding:26px 0 5px; }
/* Motion system: lightweight CSS only, so no extra JavaScript dependency is needed. */
@keyframes fadeUp { from { opacity:0; transform:translateY(12px); } to { opacity:1; transform:translateY(0); } }
@keyframes heroGradient { 0% { background-position:0% 45%; } 100% { background-position:100% 55%; } }
@keyframes orbitFloat { 0%,100% { transform:translate3d(0,0,0) rotate(0deg); } 50% { transform:translate3d(-20px,16px,0) rotate(9deg); } }
@keyframes glowFloat { 0% { transform:translate3d(0,0,0) scale(.92); opacity:.65; } 100% { transform:translate3d(-26px,-18px,0) scale(1.12); opacity:1; } }
@keyframes orbDriftA { 0% { transform:translate3d(0,0,0) scale(1); } 50% { transform:translate3d(70px,45px,0) scale(1.12); } 100% { transform:translate3d(25px,95px,0) scale(.95); } }
@keyframes orbDriftB { 0% { transform:translate3d(0,0,0) scale(.9); } 100% { transform:translate3d(-80px,-70px,0) scale(1.2); } }
@keyframes orbDriftC { 0% { transform:translate3d(0,0,0) rotate(0deg) scale(1); } 100% { transform:translate3d(-55px,-40px,0) rotate(25deg) scale(1.1); } }
@keyframes orbDriftD { 0% { transform:translate3d(0,0,0) scale(.85); } 100% { transform:translate3d(90px,60px,0) scale(1.2); } }
@keyframes navPop { 0% { transform:translateX(-5px) scale(.97); opacity:.55; } 100% { transform:translateX(0) scale(1); opacity:1; } }
@keyframes navShine { 0% { transform:translateX(-110%); } 100% { transform:translateX(110%); } }
@keyframes pageEnter { from { opacity:0; transform:translateY(16px); } to { opacity:1; transform:translateY(0); } }
.page-enter { animation: pageEnter .5s cubic-bezier(.2,.8,.2,1) both; }
@keyframes pulseDot { 0%,100% { box-shadow:0 0 0 4px rgba(83,224,189,.13),0 0 0 0 rgba(83,224,189,0); } 50% { box-shadow:0 0 0 5px rgba(83,224,189,.16),0 0 0 9px rgba(83,224,189,.04); } }
.pulse { animation:pulseDot 2.4s ease-in-out infinite; }
.result-card { animation:fadeUp .5s cubic-bezier(.2,.8,.2,1) both; }
[data-testid="stMetric"] { transition:transform .22s ease, box-shadow .22s ease; }
[data-testid="stMetric"]:hover { transform:translateY(-3px); box-shadow:0 15px 32px rgba(25,40,80,.09); }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration:.01ms !important; animation-iteration-count:1 !important; transition-duration:.01ms !important; scroll-behavior:auto !important; }
}
@media(max-width:700px) {
  .block-container { padding-left:1rem; padding-right:1rem; }
  .hero { padding:24px 21px; border-radius:19px; }
  [data-testid="stForm"] { padding:14px; }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Replay the page-enter animation each time the sidebar section changes.
components.html(
    """
    <script>
    (function () {
      const win = window.parent;
      const doc = win.document;

      // 1) Animated background drawn on a canvas behind the workspace.
      if (!win.__olistBg) {
        const startBg = function () {
          const app = doc.querySelector('.stApp');
          if (!app) return;
          let canvas = doc.getElementById('olist-bg-canvas');
          if (!canvas) {
            canvas = doc.createElement('canvas');
            canvas.id = 'olist-bg-canvas';
            app.prepend(canvas);
          }
          const ctx = canvas.getContext('2d');
          const blobs = [
            { x: 0.16, y: 0.22, r: 0.30, c: '146,128,255', ax: 0.06, ay: 0.05, sx: 0.00011, sy: 0.00009, p: 0.4 },
            { x: 0.82, y: 0.16, r: 0.26, c: '96,160,255', ax: 0.05, ay: 0.06, sx: 0.00009, sy: 0.00012, p: 1.7 },
            { x: 0.68, y: 0.62, r: 0.32, c: '168,140,255', ax: 0.07, ay: 0.05, sx: 0.00010, sy: 0.00008, p: 2.9 },
            { x: 0.28, y: 0.78, r: 0.27, c: '86,205,186', ax: 0.05, ay: 0.07, sx: 0.00008, sy: 0.00010, p: 4.1 },
            { x: 0.50, y: 0.40, r: 0.20, c: '124,170,255', ax: 0.09, ay: 0.05, sx: 0.00013, sy: 0.00010, p: 5.3 },
          ];
          const state = { w: 0, h: 0 };
          const resize = function () {
            const dpr = Math.min(win.devicePixelRatio || 1, 2);
            state.w = win.innerWidth;
            state.h = win.innerHeight;
            canvas.width = Math.floor(state.w * dpr);
            canvas.height = Math.floor(state.h * dpr);
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          };
          resize();
          win.addEventListener('resize', resize);
          const reduce = win.matchMedia && win.matchMedia('(prefers-reduced-motion: reduce)').matches;
          const draw = function (t) {
            ctx.clearRect(0, 0, state.w, state.h);
            const base = Math.max(state.w, state.h);
            for (const b of blobs) {
              const bx = (b.x + Math.sin(t * b.sx + b.p) * b.ax) * state.w;
              const by = (b.y + Math.cos(t * b.sy + b.p) * b.ay) * state.h;
              const br = b.r * base * (0.9 + 0.1 * Math.sin(t * 0.00021 + b.p));
              const g = ctx.createRadialGradient(bx, by, 0, bx, by, br);
              g.addColorStop(0, 'rgba(' + b.c + ',0.16)');
              g.addColorStop(0.55, 'rgba(' + b.c + ',0.07)');
              g.addColorStop(1, 'rgba(' + b.c + ',0)');
              ctx.fillStyle = g;
              ctx.beginPath();
              ctx.arc(bx, by, br, 0, Math.PI * 2);
              ctx.fill();
            }
            if (!reduce) win.requestAnimationFrame(draw);
          };
          win.requestAnimationFrame(draw);
        };
        if (doc.readyState === 'loading') doc.addEventListener('DOMContentLoaded', startBg);
        else startBg();
        win.__olistBg = true;
      }

      // 2) Replay the page-enter animation each time the sidebar section changes.
      if (!win.__olistPageAnim) {
        win.__olistPageAnim = true;
        function currentPage() {
          const el = doc.querySelector('[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"]');
          return el ? el.innerText.trim() : null;
        }
        function replay() {
          const root = doc.querySelector('.block-container');
          if (!root) return;
          root.querySelectorAll(':scope > div').forEach(function (el, i) {
            el.classList.remove('page-enter');
            void el.offsetWidth;
            el.style.animationDelay = Math.min(i * 50, 240) + 'ms';
            el.classList.add('page-enter');
          });
        }
        let last = currentPage();
        setInterval(function () {
          const now = currentPage();
          if (now && now !== last) { last = now; setTimeout(replay, 40); }
        }, 200);
      }
    })();
    </script>
    """,
    height=0,
)


# -----------------------------------------------------------------------------
# Data and model helpers
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model dan artefak...")
def load_artifacts():
    required = [PREPROCESSOR_PATH, MLP_MODEL_PATH, XGB_MODEL_PATH, METADATA_PATH, METRICS_PATH]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Artefak model belum tersedia: " + ", ".join(missing))

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    mlp_model = joblib.load(MLP_MODEL_PATH)
    xgb_model = joblib.load(XGB_MODEL_PATH)
    with open(METADATA_PATH, encoding="utf-8") as file:
        metadata = json.load(file)
    with open(METRICS_PATH, encoding="utf-8") as file:
        metrics = json.load(file)
    return preprocessor, mlp_model, xgb_model, metadata, metrics


@st.cache_resource
def load_tree_explainer(_model):
    return shap.TreeExplainer(_model)


def make_prediction_input(values: dict) -> pd.DataFrame:
    return pd.DataFrame([{feature: values[feature] for feature in FEATURES}], columns=FEATURES)


def shap_positive_values(explainer, transformed) -> tuple[np.ndarray, float]:
    dense = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    raw = explainer.shap_values(dense)
    if isinstance(raw, list):
        values = np.asarray(raw[1] if len(raw) > 1 else raw[0])[0]
    else:
        raw = np.asarray(raw)
        if raw.ndim == 3:
            values = raw[0, :, 1]
        else:
            values = raw[0]
    base = explainer.expected_value
    if isinstance(base, (list, np.ndarray)):
        base = np.asarray(base).reshape(-1)
        base = base[1] if len(base) > 1 else base[0]
    return np.asarray(values), float(base)


def build_waterfall_figure(model, transformed, preprocessor):
    explainer = load_tree_explainer(model)
    values, base = shap_positive_values(explainer, transformed)
    feature_names = preprocessor.get_feature_names_out()
    dense = transformed.toarray()[0] if hasattr(transformed, "toarray") else np.asarray(transformed)[0]
    explanation = shap.Explanation(
        values=values,
        base_values=base,
        data=dense,
        feature_names=feature_names,
    )
    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation, max_display=12, show=False)
    plt.tight_layout()
    return fig, values, feature_names


def style_chart_axes(ax):
    """Apply the same visual styling to charts without adding dependencies."""
    ax.set_facecolor("#ffffff")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#e7ebf4")
    ax.spines["bottom"].set_color("#e7ebf4")
    ax.tick_params(colors="#78839b", labelsize=9)
    ax.grid(axis="y", color="#edf0f6", linewidth=0.8)
    ax.set_axisbelow(True)


def show_metric_bar_chart(comparison: pd.DataFrame, *, height: float = 3.5):
    metrics_to_show = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    available = [column for column in metrics_to_show if column in comparison.columns]
    x = np.arange(len(available))
    width = 0.34
    fig, ax = plt.subplots(figsize=(10, height))
    for offset, model_name, color in [(-width / 2, "MLP", "#8b5cf6"), (width / 2, "XGBoost", "#5574f7")]:
        row = comparison[comparison["Model"] == model_name]
        if row.empty:
            continue
        values = [row.iloc[0][metric] for metric in available]
        bars = ax.bar(x + offset, values, width, label=model_name, color=color, edgecolor="none", zorder=3)
        for bar, value in zip(bars, values):
            if pd.notna(value):
                ax.text(bar.get_x() + bar.get_width() / 2, float(value) + 0.025, f"{float(value):.2f}",
                        ha="center", va="bottom", fontsize=8, color="#56627b")
    ax.set_xticks(x, available)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", color="#78839b")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    style_chart_axes(ax)
    fig.tight_layout()
    return fig


def show_risk_gauge(probability: float, threshold: float):
    from matplotlib.patches import Wedge

    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    ax.add_patch(Wedge((0, 0), 1.0, 0, 180, width=0.22, facecolor="#edf1f7", edgecolor="none"))
    if probability > 0:
        ax.add_patch(Wedge((0, 0), 1.0, 180 - 180 * probability, 180,
                           width=0.22, facecolor="#d45a76" if probability >= threshold else "#27b994",
                           edgecolor="none"))
    # Threshold indicator on the arc
    threshold_angle = np.deg2rad(180 - 180 * threshold)
    ax.plot([0.78 * np.cos(threshold_angle), 1.04 * np.cos(threshold_angle)],
            [0.78 * np.sin(threshold_angle), 1.04 * np.sin(threshold_angle)],
            color="#283655", linewidth=2.0, solid_capstyle="round")
    ax.text(0, 0.18, f"{probability:.1%}", ha="center", va="center",
            fontsize=27, fontweight="bold", color="#1b2742")
    ax.text(0, -0.08, "LATE DELIVERY PROBABILITY", ha="center", va="center",
            fontsize=8, fontweight="bold", color="#7d89a1")
    ax.text(-1.0, -0.16, "0%", ha="left", va="top", fontsize=8, color="#98a2b5")
    ax.text(1.0, -0.16, "100%", ha="right", va="top", fontsize=8, color="#98a2b5")
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-0.24, 1.12)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.5)
    return fig


def show_model_lines(comparison: pd.DataFrame):
    metrics_to_show = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    available = [column for column in metrics_to_show if column in comparison.columns]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for model_name, color, marker in [("MLP", "#8b5cf6", "o"), ("XGBoost", "#5574f7", "o")]:
        row = comparison[comparison["Model"] == model_name]
        if row.empty:
            continue
        values = [row.iloc[0][metric] for metric in available]
        ax.plot(available, values, color=color, marker=marker, linewidth=2.8,
                markersize=7, label=model_name)
        for x_pos, value in enumerate(values):
            if pd.notna(value):
                ax.annotate(f"{float(value):.3f}", (x_pos, float(value)), xytext=(0, 9),
                            textcoords="offset points", ha="center", fontsize=8, color=color)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score", color="#78839b")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    style_chart_axes(ax)
    fig.tight_layout()
    return fig


def show_confusion_matrix(matrix: np.ndarray):
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["Prediksi tepat waktu", "Prediksi terlambat"])
    ax.set_yticks([0, 1], ["Aktual tepat waktu", "Aktual terlambat"])
    ax.set_xlabel("Predicted label", color="#78839b")
    ax.set_ylabel("Actual label", color="#78839b")
    ax.tick_params(axis="x", labelrotation=0, labelsize=8)
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, f"{int(value):,}", ha="center", va="center",
                fontsize=14, fontweight="bold", color="#172440")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, fraction=0.045, pad=0.04)
    fig.tight_layout()
    return fig


def show_shap_bar_chart(importance: pd.DataFrame):
    top = importance.head(min(20, len(importance))).sort_values("mean_abs_shap", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(4.0, 0.34 * len(top))))
    values = top["mean_abs_shap"].astype(float)
    ax.barh(top["feature"], values, color="#667cf3", edgecolor="none", height=0.68)
    ax.set_xlabel("Mean absolute SHAP value", color="#78839b")
    style_chart_axes(ax)
    ax.grid(axis="x", color="#edf0f6", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def section_heading(kicker: str, title: str, subtitle: str | None = None):
    html = f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div>'
    if subtitle:
        html += f'<div class="section-subtitle">{subtitle}</div>'
    st.markdown(html, unsafe_allow_html=True)


def hero(title: str, copy: str, eyebrow: str, chip: str):
    st.markdown(
        f"""
        <div class="hero">
          <span class="hero-orb orb-1"></span><span class="hero-orb orb-2"></span>
          <span class="hero-orb orb-3"></span><span class="hero-orb orb-4"></span>
          <div class="hero-inner">
          <div class="hero-eyebrow">{eyebrow}</div>
          <h1 class="hero-title">{title.replace(chr(10), "<br>")}</h1>
          <div class="hero-copy">{copy}</div>
          <div class="hero-chip"><span class="pulse"></span>{chip}</div>
        </div></div>
        """,
        unsafe_allow_html=True,
    )


def html_metric(label: str, value: str, note: str, icon: str, tone: str):
    st.markdown(
        f"""
        <div class="panel">
          <div class="panel-icon {tone}">{icon}</div>
          <div class="panel-label">{label}</div>
          <div class="panel-value">{value}</div>
          <div class="panel-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_metric(value):
    return "—" if value is None else f"{float(value):.3f}"


def metric_dataframe(metrics: dict) -> pd.DataFrame:
    rows = []
    for model_name in ["MLP", "XGBoost"]:
        if model_name not in metrics:
            continue
        record = metrics[model_name]
        rows.append(
            {
                "Model": model_name,
                "Accuracy": record.get("accuracy"),
                "Precision": record.get("precision"),
                "Recall": record.get("recall"),
                "F1-score": record.get("f1_score"),
                "ROC-AUC": record.get("roc_auc"),
            }
        )
    return pd.DataFrame(rows)


def show_shap_waterfall(model, transformed, preprocessor):
    fig, values, names = build_waterfall_figure(model, transformed, preprocessor)
    st.pyplot(fig, clear_figure=True, use_container_width=True)
    plt.close(fig)
    return values, names


def navigate_to(page_name: str) -> None:
    """Navigate safely by updating the radio widget state in its callback phase."""
    if page_name in NAV_ITEMS:
        st.session_state["active_page"] = page_name


def render_sidebar(metadata: dict | None):
    with st.sidebar:
        brand_icon, brand_text = st.columns([0.27, 0.73], gap="small")
        with brand_icon:
            if LOGO_PATH.exists():
                st.image(str(LOGO_PATH), width=48)
            else:
                st.markdown(
                    "<div style='width:44px;height:44px;border-radius:14px;display:flex;align-items:center;justify-content:center;"
                    "background:linear-gradient(135deg,#5a7bff,#8c63ef);font-size:22px;box-shadow:0 8px 20px #080f244d;'>📦</div>",
                    unsafe_allow_html=True,
                )
        with brand_text:
            st.markdown(
                "<div style='padding:5px 0 7px;'><div style='font-family:Manrope,sans-serif;font-weight:800;font-size:1.03rem;color:#fff;'>"
                "OLIST <span style='color:#9eafff;'>AI</span></div><div style='font-size:.64rem;color:#98a7c8;letter-spacing:.075em;'>"
                "DELIVERY INTELLIGENCE</div></div>",
                unsafe_allow_html=True,
            )
        st.markdown(
            "<div style='font-size:.66rem;font-weight:800;letter-spacing:.15em;color:#7484a8;margin:7px 0 9px 9px;'>WORKSPACE</div>",
            unsafe_allow_html=True,
        )
        page = st.radio("Navigasi", NAV_ITEMS, label_visibility="collapsed", key="active_page")
        st.markdown("<hr style='margin:18px 0 15px;'>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:.66rem;font-weight:800;letter-spacing:.15em;color:#7484a8;margin-bottom:10px;'>PREDICTION SETTINGS</div>", unsafe_allow_html=True)
        model_name = st.selectbox("Model aktif", ["XGBoost", "MLP"], key="selected_model")
        threshold = st.slider("Risk threshold", 0.10, 0.90, 0.50, 0.05, key="risk_threshold")
        st.markdown(
            "<div style='font-size:.70rem;color:#8291b0;line-height:1.5;margin-top:-5px;'>Atur batas probabilitas untuk menentukan label risiko.</div>",
            unsafe_allow_html=True,
        )
        st.markdown("<hr style='margin:20px 0 12px;'>", unsafe_allow_html=True)
        if metadata:
            st.markdown(
                f"""
                <div style='border:1px solid #ffffff1b;background:#ffffff0b;border-radius:13px;padding:12px 13px;'>
                  <div style='color:#8f9fbe;font-size:.68rem;font-weight:700;'>DATASET STATUS</div>
                  <div style='color:#fff;font-size:1.18rem;font-weight:800;margin:4px 0;'>{metadata.get('dataset_rows', 0):,} <span style='font-size:.7rem;color:#aab6d0;font-weight:500;'>orders</span></div>
                  <div style='color:#8f9fbe;font-size:.70rem;'>25 engineered input features</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown(
            "<div style='font-size:.68rem;color:#6f80a5;margin-top:22px;line-height:1.6;'>UAP MACHINE LEARNING<br>Olist Brazilian E-Commerce<br><span style='color:#4fd8b5;'>●</span> Model workspace</div>",
            unsafe_allow_html=True,
        )
    return page, model_name, threshold


# -----------------------------------------------------------------------------
# Boot app
# -----------------------------------------------------------------------------
# Load metadata if available so navigation and setup screens can still be shown.
metadata_preview = None
try:
    if METADATA_PATH.exists():
        with open(METADATA_PATH, encoding="utf-8") as file:
            metadata_preview = json.load(file)
except Exception:
    metadata_preview = None

page, selected_model, threshold = render_sidebar(metadata_preview)

try:
    preprocessor, mlp_model, xgb_model, metadata, metrics = load_artifacts()
    models_ready = True
    load_error = None
except Exception as error:
    models_ready = False
    load_error = error
    preprocessor = mlp_model = xgb_model = metadata = metrics = None


# -----------------------------------------------------------------------------
# Shared page header
# -----------------------------------------------------------------------------
now_label = datetime.now().strftime("%d %b %Y")
st.markdown(
    f"""
    <div style='display:flex;justify-content:space-between;align-items:center;gap:12px;margin:0 2px 15px;'>
      <div style='color:#8490a7;font-size:.78rem;'>Workspace <span style='color:#c0c7d5;'>/</span> <b style='color:#475571;'>{page}</b></div>
      <div style='color:#9aa4b6;font-size:.74rem;'>● Local workspace &nbsp; · &nbsp; {now_label}</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# First-run / model not trained state
# -----------------------------------------------------------------------------
if not models_ready:
    hero(
        "Delivery risk,\nmade visible.",
        "Workspace analitik untuk mengukur risiko keterlambatan pengiriman dari data transaksi Olist. Selesaikan preprocessing dan training untuk mengaktifkan seluruh fitur dashboard.",
        "E-COMMERCE · MACHINE LEARNING · EXPLAINABLE AI",
        "Workspace berhasil dibuka · Model menunggu training",
    )
    section_heading("GETTING STARTED", "Aktifkan model dalam tiga langkah", "Jalankan perintah berikut dari terminal pada folder utama proyek.")
    steps = st.columns(3)
    step_items = [
        ("01", "Siapkan dataset", "Letakkan tujuh file CSV Olist di dalam folder data/raw/ sesuai nama yang tercantum di README."),
        ("02", "Bangun dataset model", "Jalankan python -m src.prepare_data untuk menggabungkan tabel, membuat fitur, dan membentuk target is_late."),
        ("03", "Latih model", "Jalankan python -m src.train untuk melatih MLP dan XGBoost, menghitung metrik, dan membuat laporan SHAP."),
    ]
    for col, (number, title, copy) in zip(steps, step_items):
        with col:
            st.markdown(
                f"<div class='step-card'><div class='step-number'>{number}</div><div class='step-title'>{title}</div><div class='step-copy'>{copy}</div></div>",
                unsafe_allow_html=True,
            )
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Perintah terminal**")
    st.code("python -m src.prepare_data\npython -m src.train\nstreamlit run app.py", language="powershell")
    st.info("Setelah training selesai, muat ulang halaman ini. File model dan metrik akan dibaca otomatis dari folder artifacts/.")
    with st.expander("Detail file artefak yang dibutuhkan"):
        st.write("", load_error)
        st.code("artifacts/\n├── preprocessor.joblib\n├── mlp_model.joblib\n├── xgb_model.joblib\n├── metrics.json\n├── metadata.json\n└── shap_global_importance.csv")
    st.markdown("<div class='footer'>OLIST DELIVERY INTELLIGENCE · UAP MACHINE LEARNING</div>", unsafe_allow_html=True)
    st.stop()


# -----------------------------------------------------------------------------
# Overview dashboard
# -----------------------------------------------------------------------------
if page == "Overview":
    hero(
        "Understand delays.\nMake smarter deliveries.",
        "Satu ruang kerja untuk membaca performa model, mengeksplorasi risiko pesanan, dan memahami faktor yang mendorong keterlambatan pengiriman e-commerce.",
        "OLIST DELIVERY INTELLIGENCE · ANALYTICS OVERVIEW",
        "MLP + XGBoost  /  SHAP explainability enabled",
    )

    best_model = max(
        [(name, values.get("f1_score", -1) or -1) for name, values in metrics.items() if name in ["MLP", "XGBoost"]],
        key=lambda item: item[1],
        default=("—", -1),
    )[0]
    late_rate = float(metadata.get("late_rate_percent", 0))
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        html_metric("TOTAL VALID ORDERS", f"{metadata.get('dataset_rows', 0):,}", "Pesanan dengan label pengiriman valid", "▦", "soft-blue")
    with c2:
        html_metric("LATE ORDER RATE", f"{late_rate:.1f}%", "Proporsi label pesanan terlambat", "↗", "soft-amber")
    with c3:
        html_metric("ENGINEERED FEATURES", str(len(FEATURES)), "Input fitur sebelum encoding", "⌘", "soft-violet")
    with c4:
        html_metric("TOP F1 MODEL", best_model, "Berdasarkan hasil data uji", "✦", "soft-mint")

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.32, 1], gap="large")
    with left:
        section_heading("MODEL PERFORMANCE", "Perbandingan performa", "Lihat bagaimana kedua model bekerja pada periode pengujian yang sama.")
        comparison = metric_dataframe(metrics)
        if not comparison.empty:
            fig = show_metric_bar_chart(comparison, height=3.6)
            st.pyplot(fig, clear_figure=True, use_container_width=True)
            plt.close(fig)
        else:
            st.info("Metrik evaluasi belum tersedia.")

    with right:
        section_heading("EXPERIMENT SNAPSHOT", "Ringkasan eksperimen", "Data testing menggunakan pesanan dengan tanggal pembelian terbaru.")
        st.markdown(
            f"""
            <div class='panel' style='padding:21px 21px 17px;'>
              <div class='panel-label'>CHRONOLOGICAL DATA SPLIT</div>
              <div style='display:flex;justify-content:space-between;align-items:end;margin:7px 0 13px;'>
                <div><div style='font-family:Manrope;font-size:1.6rem;font-weight:800;color:#192541;'>80 <span style='font-size:.9rem;color:#8a95aa;'>/ 20</span></div><div class='panel-note'>Training / testing</div></div>
                <div style='font-size:.72rem;color:#5574f7;font-weight:800;'>TIME-BASED</div>
              </div>
              <div style='height:10px;border-radius:999px;background:#e8ecf5;overflow:hidden;display:flex;'>
                <div style='width:80%;background:linear-gradient(90deg,#5574f7,#8b5cf6);'></div><div style='width:20%;background:#42d3af;'></div>
              </div>
              <div style='display:flex;justify-content:space-between;margin-top:12px;font-size:.72rem;color:#8994a9;'>
                <span>Train: {metadata.get('train_rows', 0):,}</span><span>Test: {metadata.get('test_rows', 0):,}</span>
              </div>
              <hr style='border:0;border-top:1px solid #edf0f6;margin:17px 0 13px;'>
              <div class='panel-label'>TEST PERIOD</div>
              <div style='font-size:.92rem;font-weight:800;color:#263451;'>{metadata.get('test_period_start', '—')} <span style='color:#a0a9ba;'>→</span> {metadata.get('test_period_end', '—')}</div>
              <div class='panel-note'>20% pesanan terakhir berdasarkan waktu pembelian</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    section_heading("QUICK ACCESS", "Masuk ke ruang kerja", "Pilih aktivitas yang ingin kamu lakukan.")
    q1, q2, q3 = st.columns(3, gap="medium")
    with q1:
        st.markdown("<div class='step-card'><div class='panel-icon soft-blue'>⌁</div><div class='step-title'>Prediction Studio</div><div class='step-copy'>Masukkan karakteristik pesanan dan lihat estimasi probabilitas keterlambatan.</div></div>", unsafe_allow_html=True)
        st.button(
            "Buka Prediction Studio →",
            key="go_prediction",
            use_container_width=True,
            on_click=navigate_to,
            args=("Prediction Studio",),
        )
    with q2:
        st.markdown("<div class='step-card'><div class='panel-icon soft-violet'>▥</div><div class='step-title'>Model Comparison</div><div class='step-copy'>Bandingkan accuracy, precision, recall, F1-score, ROC-AUC, dan confusion matrix.</div></div>", unsafe_allow_html=True)
        st.button(
            "Lihat Model Lab →",
            key="go_models",
            use_container_width=True,
            on_click=navigate_to,
            args=("Model Comparison",),
        )
    with q3:
        st.markdown("<div class='step-card'><div class='panel-icon soft-mint'>✧</div><div class='step-title'>SHAP Explainability</div><div class='step-copy'>Telusuri fitur yang paling memengaruhi hasil prediksi model.</div></div>", unsafe_allow_html=True)
        st.button(
            "Jelajahi SHAP →",
            key="go_shap",
            use_container_width=True,
            on_click=navigate_to,
            args=("SHAP Explainability",),
        )


# -----------------------------------------------------------------------------
# Prediction Studio
# -----------------------------------------------------------------------------
elif page == "Prediction Studio":
    hero(
        "Prediction Studio",
        "Simulasikan sebuah pesanan dan ukur peluang keterlambatannya. Ubah input, pilih model, lalu pelajari alasan di balik hasil prediksi.",
        "INTERACTIVE PREDICTION WORKSPACE",
        f"Active model: {selected_model} · Risk threshold: {threshold:.0%}",
    )
    category_options = metadata.get("category_options", {})
    product_categories = category_options.get("product_category", ["Unknown"])
    payment_types = category_options.get("payment_type", ["Unknown"])
    if not product_categories:
        product_categories = ["Unknown"]
    if not payment_types:
        payment_types = ["Unknown"]
    days = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

    section_heading("ORDER CONFIGURATION", "Bangun skenario pesanan", "Isi informasi yang diketahui pada saat pesanan dibuat. Nilai awal hanya contoh simulasi.")
    with st.form("prediction_form"):
        st.markdown("<div class='section-kicker'>01 · ORDER TIMELINE</div>", unsafe_allow_html=True)
        a1, a2, a3 = st.columns(3, gap="large")
        purchase_month = a1.selectbox("Bulan pembelian", list(range(1, 13)), index=5)
        purchase_day = a2.selectbox("Hari pembelian", days, index=2)
        purchase_year = a3.selectbox("Tahun pembelian", [2016, 2017, 2018], index=1)
        b1, b2, b3 = st.columns(3, gap="large")
        purchase_hour = b1.slider("Jam pembelian", 0, 23, 14)
        estimated_days = b2.slider("Estimasi pengiriman (hari)", 1.0, 45.0, 15.0, 0.5)
        shipping_deadline = b3.slider("Jarak ke batas waktu penjual (hari)", 0.0, 15.0, 2.0, 0.5)

        st.markdown("<hr><div class='section-kicker'>02 · DELIVERY & PRODUCT</div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3, gap="large")
        customer_state = c1.selectbox("Negara bagian pelanggan", BRAZIL_STATES, index=BRAZIL_STATES.index("SP"))
        seller_state = c2.selectbox("Negara bagian penjual", BRAZIL_STATES, index=BRAZIL_STATES.index("SP"))
        product_category = c3.selectbox("Kategori produk", product_categories)
        d1, d2, d3 = st.columns(3, gap="large")
        item_count = d1.number_input("Jumlah item", min_value=1, max_value=30, value=1)
        distinct_products = d2.number_input("Jumlah produk berbeda", min_value=1, max_value=20, value=1)
        distinct_sellers = d3.number_input("Jumlah penjual berbeda", min_value=1, max_value=10, value=1)

        st.markdown("<hr><div class='section-kicker'>03 · ORDER VALUE & PAYMENT</div>", unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3, gap="large")
        total_price = e1.number_input("Total harga produk (BRL)", min_value=0.0, value=150.0, step=10.0)
        total_freight = e2.number_input("Total biaya kirim (BRL)", min_value=0.0, value=25.0, step=5.0)
        payment_value = e3.number_input("Total pembayaran (BRL)", min_value=0.0, value=175.0, step=10.0)
        f1, f2, f3 = st.columns(3, gap="large")
        avg_item_price = f1.number_input("Rata-rata harga per item (BRL)", min_value=0.0, value=150.0, step=10.0)
        max_item_price = f2.number_input("Harga item tertinggi (BRL)", min_value=0.0, value=150.0, step=10.0)
        total_weight = f3.number_input("Total berat produk (gram)", min_value=0.0, value=1500.0, step=100.0)
        g1, g2, g3 = st.columns(3, gap="large")
        payment_type = g1.selectbox("Metode pembayaran", payment_types)
        installments = g2.number_input("Jumlah cicilan maksimum", min_value=0, max_value=30, value=1)
        payment_methods = g3.number_input("Jumlah metode pembayaran", min_value=1, max_value=10, value=1)

        with st.expander("Advanced product attributes", expanded=False):
            h1, h2, h3 = st.columns(3, gap="large")
            avg_volume = h1.number_input("Rata-rata volume produk (cm³)", min_value=0.0, value=2500.0, step=250.0)
            avg_photos = h2.number_input("Rata-rata jumlah foto", min_value=0.0, value=2.0, step=1.0)
            avg_description = h3.number_input("Rata-rata panjang deskripsi", min_value=0.0, value=500.0, step=50.0)

        submitted = st.form_submit_button("✦  Analyze delivery risk", use_container_width=True)

    if submitted:
        weekday_index = days.index(purchase_day)
        values = {
            "purchase_year": purchase_year,
            "purchase_month": purchase_month,
            "purchase_day_of_week": weekday_index,
            "purchase_hour": purchase_hour,
            "purchase_is_weekend": int(weekday_index >= 5),
            "estimated_delivery_days": estimated_days,
            "avg_shipping_deadline_days": shipping_deadline,
            "n_items": item_count,
            "n_distinct_products": distinct_products,
            "n_sellers": distinct_sellers,
            "total_price": total_price,
            "total_freight": total_freight,
            "avg_item_price": avg_item_price,
            "max_item_price": max_item_price,
            "total_product_weight_g": total_weight,
            "avg_product_volume_cm3": avg_volume,
            "avg_photos_qty": avg_photos,
            "avg_description_length": avg_description,
            "payment_value": payment_value,
            "max_payment_installments": installments,
            "n_payment_methods": payment_methods,
            "customer_state": customer_state,
            "seller_state": seller_state,
            "product_category": product_category,
            "payment_type": payment_type,
        }
        input_df = make_prediction_input(values)
        transformed = preprocessor.transform(input_df)
        model = xgb_model if selected_model == "XGBoost" else mlp_model
        probability = float(model.predict_proba(transformed)[0, 1])
        st.session_state.last_prediction = {
            "values": values,
            "probability": probability,
            "model_name": selected_model,
        }

    if "last_prediction" in st.session_state:
        result = st.session_state.last_prediction
        probability = float(result["probability"])
        is_late = probability >= threshold
        result_class = "danger" if is_late else "success"
        st.markdown("<br>", unsafe_allow_html=True)
        section_heading("ANALYSIS RESULT", "Risk assessment", "Probabilitas diinterpretasikan menggunakan threshold yang kamu atur pada sidebar.")
        res_left, res_right = st.columns([1.05, 1], gap="large")
        with res_left:
            status_text = "HIGHER DELIVERY RISK" if is_late else "LOWER DELIVERY RISK"
            status_label = "Berisiko terlambat" if is_late else "Diprediksi tepat waktu"
            st.markdown(
                f"""
                <div class='result-card {result_class}'>
                  <div class='result-kicker'>{status_text}</div>
                  <div class='result-number'>{probability:.1%}</div>
                  <div class='result-caption'>Probabilitas pesanan terlambat menurut model {result.get('model_name', selected_model)}.</div>
                  <div class='badge-inline'>{status_label} · Threshold {threshold:.0%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)
            st.progress(min(max(probability, 0.0), 1.0), text="Probabilitas keterlambatan")
            st.caption("Estimasi ini merupakan hasil model dari pola historis dan bukan jaminan waktu pengiriman aktual.")
        with res_right:
            gauge = show_risk_gauge(probability, threshold)
            st.pyplot(gauge, clear_figure=True, use_container_width=True)
            plt.close(gauge)

        with st.expander("Lihat detail input pesanan", expanded=False):
            st.dataframe(pd.DataFrame([result["values"]]).T.rename(columns={0: "Input value"}), use_container_width=True)

        if result.get("model_name") == "XGBoost":
            st.markdown("<br>", unsafe_allow_html=True)
            section_heading("LOCAL EXPLANATION", "Why did the model predict this?", "SHAP menunjukkan fitur yang menaikkan atau menurunkan output model untuk pesanan ini.")
            try:
                transformed_last = preprocessor.transform(make_prediction_input(result["values"]))
                shap_values, names = show_shap_waterfall(xgb_model, transformed_last, preprocessor)
                top_idx = np.argsort(np.abs(shap_values))[::-1][:6]
                shap_summary = pd.DataFrame({"Feature": np.asarray(names)[top_idx], "SHAP value": shap_values[top_idx]})
                shap_summary["Direction"] = np.where(shap_summary["SHAP value"] >= 0, "Mendorong terlambat", "Mendorong tepat waktu")
                st.dataframe(shap_summary, use_container_width=True, hide_index=True)
                st.caption("Nilai SHAP positif mendorong output model ke arah kelas terlambat; nilai negatif mendorong output ke arah kelas tepat waktu.")
            except Exception as error:
                st.warning(f"SHAP lokal belum dapat ditampilkan: {error}")
        else:
            st.info("Penjelasan SHAP lokal di workspace ini difokuskan pada XGBoost menggunakan TreeExplainer. Model MLP tetap dapat dievaluasi dan dibandingkan pada halaman Model Comparison.")
    else:
        st.markdown("<div class='info-strip'>Belum ada hasil prediksi. Isi konfigurasi pesanan di atas, lalu klik <b>Analyze delivery risk</b> untuk memulai simulasi.</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Model comparison page
# -----------------------------------------------------------------------------
elif page == "Model Comparison":
    hero(
        "Two models.\nOne delivery challenge.",
        "Bandingkan kemampuan MLP dan XGBoost dalam mengenali pesanan yang berpotensi terlambat. Jangan hanya melihat accuracy—periksa juga precision, recall, F1-score, dan ROC-AUC.",
        "MODEL LAB · EVALUATION & BENCHMARK",
        "Chronological holdout · 80% train / 20% test",
    )
    comparison = metric_dataframe(metrics)
    section_heading("EVALUATION METRICS", "Performance benchmark", "Seluruh metrik dihitung pada test set yang sama.")
    if not comparison.empty:
        display_df = comparison.copy()
        for column in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]:
            display_df[column] = display_df[column].apply(lambda value: "—" if pd.isna(value) else f"{value:.4f}")
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        fig = show_model_lines(comparison)
        st.pyplot(fig, clear_figure=True, use_container_width=True)
        plt.close(fig)

        model_for_matrix = st.selectbox("Confusion matrix model", ["XGBoost", "MLP"], key="confusion_model")
        cm = metrics.get(model_for_matrix, {}).get("confusion_matrix")
        if cm and len(cm) == 2:
            matrix = np.asarray(cm)
            heat = show_confusion_matrix(matrix)
            st.pyplot(heat, clear_figure=True, use_container_width=True)
            plt.close(heat)
    st.markdown(
        f"<div class='info-strip'><b>Test period:</b> {metadata.get('test_period_start', '—')} sampai {metadata.get('test_period_end', '—')}. <b>Metode split:</b> {metadata.get('split_method', 'Chronological 80:20')}.</div>",
        unsafe_allow_html=True,
    )
    with st.expander("Cara membaca metrik evaluasi"):
        st.markdown(
            "- **Accuracy:** proporsi seluruh prediksi yang benar.\n"
            "- **Precision:** dari semua pesanan yang diprediksi terlambat, berapa yang benar-benar terlambat.\n"
            "- **Recall:** dari semua pesanan yang benar-benar terlambat, berapa yang berhasil ditemukan.\n"
            "- **F1-score:** keseimbangan precision dan recall.\n"
            "- **ROC-AUC:** kemampuan model membedakan dua kelas pada berbagai threshold."
        )


# -----------------------------------------------------------------------------
# SHAP explainability page
# -----------------------------------------------------------------------------
elif page == "SHAP Explainability":
    hero(
        "Not just a prediction.\nA reason behind it.",
        "Explainable AI membantu kita memahami fitur mana yang paling berkontribusi terhadap prediksi keterlambatan, baik secara keseluruhan maupun untuk satu pesanan tertentu.",
        "EXPLAINABLE AI · SHAP INSIGHTS",
        "Global feature importance + local waterfall explanation",
    )
    section_heading("GLOBAL EXPLANATION", "What drives delivery risk?", "Mean absolute SHAP mengukur besarnya kontribusi fitur terhadap output model pada sampel test set.")
    if SHAP_IMPORTANCE_PATH.exists():
        importance = pd.read_csv(SHAP_IMPORTANCE_PATH)
        importance = importance.dropna(subset=["feature", "mean_abs_shap"]).sort_values("mean_abs_shap", ascending=False)
        if not importance.empty:
            fig = show_shap_bar_chart(importance)
            st.pyplot(fig, clear_figure=True, use_container_width=True)
            plt.close(fig)
            top_feature = importance.iloc[0]
            st.markdown(
                f"<div class='info-strip'><b>Most influential feature in this report:</b> {top_feature['feature']} — mean absolute SHAP value {top_feature['mean_abs_shap']:.5f}. Besarnya nilai menunjukkan kekuatan kontribusi rata-rata, bukan arah pengaruh.</div>",
                unsafe_allow_html=True,
            )
            with st.expander("Lihat tabel SHAP lengkap"):
                st.dataframe(importance.rename(columns={"feature": "Feature", "mean_abs_shap": "Mean absolute SHAP"}), use_container_width=True, hide_index=True)
        else:
            st.info("File SHAP ditemukan tetapi belum berisi data fitur.")
    else:
        st.warning("Laporan SHAP global belum ditemukan. Jalankan python -m src.train untuk membuatnya.")

    st.markdown("<br>", unsafe_allow_html=True)
    section_heading("HOW TO INTERPRET", "Memahami output SHAP", "SHAP menguraikan prediksi menjadi kontribusi dari setiap fitur.")
    info1, info2 = st.columns(2, gap="medium")
    with info1:
        st.markdown("<div class='step-card'><div class='panel-icon soft-mint'>＋</div><div class='step-title'>Kontribusi positif</div><div class='step-copy'>Nilai SHAP positif mendorong output model ke arah kelas terlambat (kelas 1).</div></div>", unsafe_allow_html=True)
    with info2:
        st.markdown("<div class='step-card'><div class='panel-icon soft-blue'>－</div><div class='step-title'>Kontribusi negatif</div><div class='step-copy'>Nilai SHAP negatif mendorong output model menjauh dari kelas terlambat, menuju kelas tepat waktu (kelas 0).</div></div>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Ingin melihat penjelasan satu pesanan?** Buka halaman Prediction Studio, pilih model XGBoost, lalu jalankan simulasi. Waterfall plot lokal akan muncul pada hasil prediksi.")
    st.button(
        "Open Prediction Studio →",
        key="go_prediction_from_shap",
        use_container_width=False,
        on_click=navigate_to,
        args=("Prediction Studio",),
    )


# -----------------------------------------------------------------------------
# Project guide page
# -----------------------------------------------------------------------------
elif page == "Project Guide":
    hero(
        "The project,\nfrom data to decision.",
        "Ringkasan alur eksperimen, definisi target, arsitektur model, dan teknologi yang digunakan dalam proyek UAP Machine Learning.",
        "PROJECT DOCUMENTATION",
        "Brazilian E-Commerce Public Dataset · Olist",
    )
    section_heading("PROJECT PIPELINE", "How the system works", "Setiap tahap menghasilkan komponen yang digunakan oleh tahap berikutnya.")
    pipeline_cols = st.columns(4, gap="medium")
    pipeline_items = [
        ("01", "Data integration", "Menggabungkan pesanan, pelanggan, item, produk, penjual, dan pembayaran."),
        ("02", "Feature engineering", "Agregasi per pesanan, ekstraksi tanggal, dan pembentukan label is_late."),
        ("03", "Model training", "Melatih Feedforward Neural Network (MLP) dan XGBoost."),
        ("04", "Explain & deploy", "Mengevaluasi model, menghitung SHAP, dan menyajikan prediksi lewat Streamlit."),
    ]
    for col, (number, title, copy) in zip(pipeline_cols, pipeline_items):
        with col:
            st.markdown(f"<div class='step-card'><div class='step-number'>{number}</div><div class='step-title'>{title}</div><div class='step-copy'>{copy}</div></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    section_heading("TARGET DEFINITION", "What does the model predict?", "Klasifikasi biner berdasarkan perbandingan tanggal aktual dengan tanggal estimasi pengiriman.")
    t1, t2 = st.columns(2, gap="medium")
    with t1:
        st.markdown("<div class='panel'><div class='panel-icon soft-mint'>✓</div><div class='step-title'>0 · Tepat waktu</div><div class='step-copy'>Tanggal aktual diterima pelanggan sama dengan atau lebih awal dari tanggal estimasi.</div></div>", unsafe_allow_html=True)
    with t2:
        st.markdown("<div class='panel'><div class='panel-icon soft-amber'>!</div><div class='step-title'>1 · Terlambat</div><div class='step-copy'>Tanggal aktual diterima pelanggan melewati tanggal estimasi.</div></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    section_heading("MODEL & TECHNOLOGY", "The stack behind the application")
    tech = pd.DataFrame(
        [
            ["Feedforward Neural Network (MLP)", "Neural network dengan hidden layer 128 dan 64 neuron, aktivasi ReLU, optimizer Adam, dan early stopping."],
            ["XGBoost", "Gradient-boosted decision trees untuk mempelajari hubungan non-linear pada data tabular."],
            ["SHAP", "TreeExplainer untuk penjelasan kontribusi fitur secara global dan lokal pada XGBoost."],
            ["Streamlit", "Framework Python untuk membangun dashboard interaktif dan simulasi prediksi."],
            ["Scikit-learn", "Preprocessing, imputasi, standardisasi, encoding, dan evaluasi model."],
        ],
        columns=["Component", "Description"],
    )
    st.dataframe(tech, use_container_width=True, hide_index=True)
    with st.expander("Research considerations & limitations"):
        st.markdown(
            "- Target hanya dapat dihitung pada pesanan berstatus `delivered` yang memiliki tanggal aktual dan estimasi.\n"
            "- Tanggal aktual pengiriman tidak digunakan sebagai fitur prediksi.\n"
            "- Data dibagi secara kronologis agar test set merepresentasikan periode yang lebih baru.\n"
            "- Hasil merupakan eksperimen historis, bukan jaminan prediksi operasional.\n"
            "- Pastikan setiap fitur yang digunakan benar-benar tersedia pada waktu prediksi dalam implementasi nyata."
        )


st.markdown(
    "<div class='footer'>OLIST DELIVERY INTELLIGENCE · MACHINE LEARNING FINAL EXAM · BUILT WITH STREAMLIT</div>",
    unsafe_allow_html=True,
)
