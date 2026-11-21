"""AgriVision AI — themed, grouped navigation and home page."""

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from services.translation_service import get_translation_service

st.set_page_config(
    page_title="AgriVision AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "language" not in st.session_state:
    st.session_state["language"] = "en"

translations = get_translation_service()

with st.sidebar:
    st.markdown("### 🌾 AgriVision AI")
    current_language = st.session_state["language"]
    language = st.radio(
        translations.t("select_language", current_language),
        options=["English", "हिन्दी (Hindi)"],
        index=0 if current_language == "en" else 1,
        label_visibility="collapsed",
        key="home_language_choice",
    )
    selected_language = "hi" if "Hindi" in language else "en"
    if selected_language != st.session_state["language"]:
        st.session_state["language"] = selected_language
        st.rerun()
    st.caption(
        "फसल स्वास्थ्य · मौसम जोखिम · खेत की जानकारी"
        if st.session_state["language"] == "hi"
        else "Crop health · Weather risk · Field insights"
    )

st.markdown("""
<style>
  :root {--agri-ink:#173a2c;--agri-green:#236747;--agri-muted:#68796f;--agri-line:#dfe8df;--agri-paper:#fff;--agri-lime:#d8edbb;}
  .stApp {background:#f5f7f2;color:var(--agri-ink);}
  .block-container {max-width:1240px;padding:1.6rem 2rem 2.7rem;}
  [data-testid="stSidebar"] {background:#edf3eb;border-right:1px solid #dfe8df;}
  [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {color:var(--agri-ink);letter-spacing:-.02em;}
  [data-testid="stSidebarNav"] {padding-top:.55rem;}
  [data-testid="stSidebarNav"] a {border-radius:11px;margin:3px 0;min-height:2.6rem;}
  [data-testid="stSidebarNav"] a[aria-current="page"] {background:#dfece2;color:#174a32;font-weight:650;}
  h1,h2,h3 {letter-spacing:-.025em;color:var(--agri-ink);}
  h1 {font-size:2.05rem !important;}
  h2 {font-size:1.45rem !important;}
  h3 {font-size:1.1rem !important;}
  p,[data-testid="stCaptionContainer"] {color:var(--agri-muted);}
  [data-testid="stVerticalBlockBorderWrapper"] {border-radius:18px;border-color:var(--agri-line);background:var(--agri-paper);}
  [data-testid="stMetric"] {background:#fff;border:1px solid var(--agri-line);border-radius:14px;padding:.8rem 1rem;}
  button[kind="primary"] {background:var(--agri-green);border-color:var(--agri-green);font-weight:650;min-height:3rem;}
  button[kind="primary"]:hover {background:#194f36;border-color:#194f36;}
  .home-hero {display:grid;grid-template-columns:minmax(0,1fr) 240px;align-items:center;gap:2rem;
    padding:2rem 2.2rem;border-radius:24px;min-height:250px;
    background:radial-gradient(circle at 84% 20%,rgba(208,235,177,.18),transparent 23%),linear-gradient(118deg,#123c2b 0%,#1e6544 64%,#327953 100%);
    color:#f7fff9;margin:0 0 1.1rem;box-shadow:0 12px 32px rgba(24,56,43,.12);overflow:hidden;}
  .home-hero h1 {color:#fff !important;margin:.55rem 0 .65rem;font-size:2.45rem !important;line-height:1.12;max-width:740px;}
  .home-hero p {color:#e3f0e5;font-size:1.02rem;margin:0;max-width:690px;line-height:1.6;}
  .home-eyebrow {color:#d6eadb;text-transform:uppercase;letter-spacing:.14em;font-size:.72rem;font-weight:750;}
  .hero-visual {min-height:170px;border:1px solid rgba(255,255,255,.23);border-radius:20px;background:rgba(255,255,255,.09);display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:1rem;}
  .hero-leaf {width:70px;height:70px;border-radius:50%;background:var(--agri-lime);display:grid;place-items:center;font-size:2.1rem;box-shadow:0 8px 24px rgba(0,0,0,.15);margin-bottom:.75rem;}
  .hero-visual strong {color:#fff;font-size:1rem;}
  .hero-visual span {color:#d8eade;font-size:.82rem;margin-top:.25rem;}
  .home-action-note {font-size:.86rem;color:#68796f;padding:.15rem 0;}
  .home-section-title {font-size:1.2rem;font-weight:700;color:var(--agri-ink);margin:.4rem 0 .7rem;}
  .step-card {height:100%;padding:1rem 1.05rem;border:1px solid var(--agri-line);border-radius:16px;background:#fff;}
  .step-number {display:inline-grid;place-items:center;width:30px;height:30px;border-radius:50%;background:#e8f2df;color:#286344;font-size:.8rem;font-weight:750;margin-bottom:.55rem;}
  .step-card strong {display:block;color:#234634;font-size:.98rem;}
  .step-card span {display:block;color:#718078;font-size:.82rem;margin-top:.2rem;line-height:1.45;}
  .home-tool-title {font-size:1.03rem;font-weight:700;color:var(--agri-ink);margin-bottom:.3rem;}
  @media (max-width: 760px) {
    .block-container {padding:1rem .85rem 2rem;}
    h1 {font-size:1.8rem !important;}
    .home-hero {grid-template-columns:1fr;padding:1.35rem;border-radius:18px;gap:1rem;}
    .home-hero h1 {font-size:1.9rem !important;}
    .hero-visual {display:none;}
  }
</style>
""", unsafe_allow_html=True)


def render_home():
    lang = st.session_state["language"]

    hero_title = "A healthier crop starts with one leaf." if lang == "en" else "फसल की बेहतर देखभाल, एक पत्ती से शुरू।"
    hero_text = "Get a quick, easy-to-understand screening from a leaf photo—then decide whether to keep watching or ask an expert." if lang == "en" else "पत्ती की तस्वीर से आसान प्रारंभिक जाँच पाएँ—फिर तय करें कि निगरानी रखें या विशेषज्ञ से पूछें।"
    st.markdown(
        f'<div class="home-hero"><div><div class="home-eyebrow">AgriVision · field companion</div>'
        f'<h1>{hero_title}</h1><p>{hero_text}</p></div>'
        f'<div class="hero-visual"><div class="hero-leaf">🌿</div><strong>Photo · Crop · Insight</strong>'
        f'<span>A simple check for your next step</span></div></div>',
        unsafe_allow_html=True,
    )

    action_col, note_col = st.columns([.38, .62], gap="large")
    with action_col:
        action_label = "Check a leaf" if lang == "en" else "पत्ती जाँचें"
        if st.button(action_label, type="primary", icon="🌿", width="stretch", key="home_check_leaf"):
            st.switch_page("pages/1_Disease_Detection.py")
    with note_col:
        action_note = "📷 Use a close, well-lit photo of one leaf. Choose its crop before viewing a result." if lang == "en" else "📷 एक पत्ती की साफ़, रोशनी वाली तस्वीर लें। परिणाम देखने से पहले फसल चुनें।"
        st.markdown(f'<div class="home-action-note">{action_note}</div>', unsafe_allow_html=True)

    step_heading = "Three simple steps" if lang == "en" else "तीन आसान कदम"
    st.markdown(f'<div class="home-section-title">{step_heading}</div>', unsafe_allow_html=True)
    step_cols = st.columns(3, gap="medium")
    step_content = [
        ("01", "Take a clear photo", "One leaf, in good light") if lang == "en" else ("01", "साफ़ तस्वीर लें", "एक पत्ती, अच्छी रोशनी में"),
        ("02", "Choose the crop", "Match the plant in your photo") if lang == "en" else ("02", "फसल चुनें", "तस्वीर में दिख रहे पौधे के अनुसार"),
        ("03", "Review your result", "Use it as a helpful first check") if lang == "en" else ("03", "परिणाम देखें", "इसे शुरुआती जाँच मानें"),
    ]
    for column, (number, title, detail) in zip(step_cols, step_content):
        with column:
            st.markdown(f'<div class="step-card"><div class="step-number">{number}</div><strong>{title}</strong><span>{detail}</span></div>', unsafe_allow_html=True)

    more_heading = "More from AgriVision" if lang == "en" else "AgriVision की अन्य सुविधाएँ"
    st.markdown(f'<div class="home-section-title" style="margin-top:1.5rem">{more_heading}</div>', unsafe_allow_html=True)
    secondary = st.columns(2, gap="medium")
    with secondary[0]:
        with st.container(border=True):
            st.markdown('<div class="home-tool-title">🌦️ Weather risk</div>' if lang == "en" else '<div class="home-tool-title">🌦️ मौसम जोखिम</div>', unsafe_allow_html=True)
            st.caption("See whether local weather may favor some crop diseases." if lang == "en" else "स्थानीय मौसम कुछ फसल रोगों के अनुकूल है या नहीं, देखें।")
            if st.button("Check local weather" if lang == "en" else "मौसम देखें", key="home_weather", width="stretch"):
                st.switch_page("pages/4_Weather_Assessment.py")
    with secondary[1]:
        with st.container(border=True):
            st.markdown('<div class="home-tool-title">🗂️ Your scans</div>' if lang == "en" else '<div class="home-tool-title">🗂️ आपके स्कैन</div>', unsafe_allow_html=True)
            st.caption("Review saved results and feedback." if lang == "en" else "सहेजे गए परिणाम और प्रतिक्रियाएँ देखें।")
            if st.button("Open scan history" if lang == "en" else "स्कैन इतिहास खोलें", key="home_scans", width="stretch"):
                st.switch_page("pages/5_Prediction_History.py")

    with st.expander("Project and analysis tools" if lang == "en" else "परियोजना और विश्लेषण उपकरण"):
        st.caption("Detailed tools for project review and deeper analysis." if lang == "en" else "परियोजना समीक्षा और विस्तृत विश्लेषण के लिए उपकरण।")
        tools = st.columns(3)
        tools[0].page_link("pages/3_Severity_Analysis.py", label="Damage estimate" if lang == "en" else "क्षति अनुमान", width="stretch")
        tools[1].page_link("pages/2_Model_Comparison.py", label="Model benchmark" if lang == "en" else "मॉडल बेंचमार्क", width="stretch")
        tools[2].page_link("pages/7_About.py", label="Project guide" if lang == "en" else "परियोजना मार्गदर्शिका", width="stretch")


navigation_translations = get_translation_service()
navigation_language = st.session_state["language"]
home_page = st.Page(
    render_home,
    title="Home" if navigation_language == "en" else "मुखपृष्ठ",
    icon="🏡",
    default=True,
)
pages = {
    ("शुरू करें" if navigation_language == "hi" else "GET STARTED"): [
        home_page,
        st.Page("pages/1_Disease_Detection.py", title=navigation_translations.t("nav_detection", navigation_language), icon="🌿"),
        st.Page("pages/4_Weather_Assessment.py", title=navigation_translations.t("nav_weather", navigation_language), icon="🌤️"),
    ],
    ("मेरे स्कैन" if navigation_language == "hi" else "MY SCANS"): [
        st.Page("pages/5_Prediction_History.py", title=navigation_translations.t("nav_history", navigation_language), icon="🗃️"),
    ],
    ("परियोजना उपकरण" if navigation_language == "hi" else "PROJECT TOOLS"): [
        st.Page("pages/3_Severity_Analysis.py", title=navigation_translations.t("nav_severity", navigation_language), icon="🔎"),
        st.Page("pages/2_Model_Comparison.py", title=navigation_translations.t("nav_comparison", navigation_language), icon="📊"),
        st.Page("pages/6_Dashboard.py", title=navigation_translations.t("nav_dashboard", navigation_language), icon="📈"),
        st.Page("pages/7_About.py", title=navigation_translations.t("nav_about", navigation_language), icon="📘"),
    ],
}

st.navigation(pages, position="sidebar", expanded=True).run()
