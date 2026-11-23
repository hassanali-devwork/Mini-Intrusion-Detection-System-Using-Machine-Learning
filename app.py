"""
Network Intrusion Detection System - Streamlit Web Application
Dataset: UNSW-NB15
Model: Random Forest

Main application entry point.
Run: streamlit run app.py
"""

import streamlit as st

# ============================================================
# PAGE CONFIGURATION (must be the first Streamlit command)
# ============================================================
st.set_page_config(
    page_title="Network Intrusion Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# THEME
# ============================================================
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ---------- Hide default sidebar / chrome ---------- */
[data-testid="stSidebar"], [data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] { display: none !important; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }

/* ---------- Background ---------- */
.stApp {
    background-color: #070b16;
    background-image:
        radial-gradient(ellipse at 0% 0%, rgba(79, 70, 229, 0.22) 0px, transparent 55%),
        radial-gradient(ellipse at 100% 0%, rgba(6, 182, 212, 0.16) 0px, transparent 50%),
        radial-gradient(ellipse at 50% 100%, rgba(16, 185, 129, 0.07) 0px, transparent 55%);
    background-attachment: fixed;
    color: #e2e8f0;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1280px; }

/* ---------- Typography ---------- */
h1, h2, h3, h4 { font-weight: 700; letter-spacing: -0.3px; }
h1 {
    font-size: 2.4rem; margin-bottom: .4rem;
    background: linear-gradient(90deg, #ffffff 0%, #a5b4fc 55%, #67e8f9 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
h2, h3 { color: #a5b4fc; }
p, li { color: #cbd5e1; }
hr { border-color: rgba(148, 163, 184, 0.14); margin: 1.2rem 0; }

/* ---------- Brand bar ---------- */
.brand-bar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 20px; margin-bottom: 14px;
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.13);
    border-radius: 16px; backdrop-filter: blur(14px);
}
.brand { display: flex; align-items: center; gap: 14px; }
.brand-logo {
    width: 44px; height: 44px; border-radius: 12px; font-size: 1.4rem;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, #6366f1, #06b6d4);
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.4);
}
.brand-title { font-size: 1.15rem; font-weight: 800; color: #f8fafc; line-height: 1.2; }
.brand-sub { font-size: .78rem; color: #94a3b8; }
.status-chip {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 14px; border-radius: 999px; font-size: .78rem; font-weight: 600;
    color: #34d399; background: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.3);
}
.status-chip .dot {
    width: 8px; height: 8px; border-radius: 50%; background: #10b981;
    animation: pulse-green 1.8s infinite;
}
@keyframes pulse-green {
    0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, .6); }
    100% { box-shadow: 0 0 0 9px rgba(16, 185, 129, 0); }
}

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
    background: rgba(30, 41, 59, 0.55); color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.16); border-radius: 12px;
    padding: .55rem 1rem; font-weight: 600; letter-spacing: .3px;
    transition: all .25s ease; backdrop-filter: blur(10px);
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: rgba(99, 102, 241, 0.16); border-color: rgba(129, 140, 248, 0.65);
    color: #fff; transform: translateY(-2px); box-shadow: 0 8px 22px rgba(79, 70, 229, 0.22);
}
.stButton > button:active { transform: translateY(0); }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #6366f1 0%, #06b6d4 100%);
    border: none; color: #fff; box-shadow: 0 6px 20px rgba(99, 102, 241, 0.38);
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {
    filter: brightness(1.1); box-shadow: 0 10px 26px rgba(99, 102, 241, 0.5);
}

/* ---------- Metric cards ---------- */
[data-testid="stMetric"] {
    background: rgba(15, 23, 42, 0.62); border: 1px solid rgba(148, 163, 184, 0.13);
    border-radius: 14px; padding: 14px 18px; backdrop-filter: blur(10px);
}
[data-testid="stMetricLabel"] { color: #94a3b8; font-weight: 500; }
[data-testid="stMetricValue"] { color: #f8fafc; font-weight: 800; }

/* ---------- Containers, tables, inputs ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px;
}
[data-testid="stDataFrame"] {
    border: 1px solid rgba(148, 163, 184, 0.13); border-radius: 12px; overflow: hidden;
}
[data-testid="stFileUploader"] section {
    background: rgba(15, 23, 42, 0.55); border: 1.5px dashed rgba(129, 140, 248, 0.45);
    border-radius: 14px;
}
[data-testid="stExpander"] {
    background: rgba(15, 23, 42, 0.5); border: 1px solid rgba(148, 163, 184, 0.13); border-radius: 12px;
}
.stTabs [data-baseweb="tab"] { font-weight: 600; }
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-thumb { background: rgba(129, 140, 248, .35); border-radius: 8px; }

/* ---------- Reusable components ---------- */
.card {
    background: rgba(15, 23, 42, 0.62); border: 1px solid rgba(148, 163, 184, 0.13);
    border-radius: 16px; padding: 20px 24px; backdrop-filter: blur(12px); height: 100%;
}
.card h4 { margin: 0 0 .6rem 0; color: #c7d2fe; font-size: 1.05rem; }
.card p, .card li { font-size: .93rem; line-height: 1.65; color: #94a3b8; margin: 0 0 .4rem 0; }
.hero {
    padding: 30px 32px; border-radius: 20px; margin-bottom: 18px;
    background: linear-gradient(135deg, rgba(79, 70, 229, 0.22), rgba(6, 182, 212, 0.12));
    border: 1px solid rgba(129, 140, 248, 0.25);
}
.hero p { font-size: 1.05rem; color: #cbd5e1; max-width: 820px; margin: 0; }
.stat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 18px; }
.stat {
    background: rgba(15, 23, 42, 0.62); border: 1px solid rgba(148, 163, 184, 0.13);
    border-radius: 16px; padding: 18px 20px; position: relative; overflow: hidden;
}
.stat::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--c); }
.stat .v { font-size: 2rem; font-weight: 800; color: var(--c); line-height: 1.1; }
.stat .l { font-size: .8rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }
.steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 6px 0 18px; }
.step { background: rgba(15, 23, 42, 0.62); border: 1px solid rgba(148, 163, 184, 0.13);
        border-radius: 16px; padding: 18px 20px; }
.step .n {
    width: 30px; height: 30px; border-radius: 50%; margin-bottom: 10px;
    display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: .9rem;
    background: linear-gradient(135deg, #6366f1, #06b6d4); color: #fff;
}
.step b { color: #e2e8f0; }
.step p { font-size: .88rem; color: #94a3b8; margin: .3rem 0 0 0; }
.chip {
    display: inline-block; padding: 4px 12px; margin: 3px 4px 3px 0; border-radius: 999px;
    font-size: .78rem; font-weight: 600; color: #a5b4fc;
    background: rgba(99, 102, 241, 0.13); border: 1px solid rgba(129, 140, 248, 0.3);
}
.notice {
    padding: 16px 20px; border-radius: 14px; font-size: .92rem; color: #fde68a;
    background: rgba(245, 158, 11, 0.09); border: 1px solid rgba(245, 158, 11, 0.3);
}
.app-footer { text-align: center; color: #64748b; font-size: .8rem; margin-top: 2.2rem; }
.success-text { color: #10b981; font-weight: 600; }
.danger-text { color: #ef4444; font-weight: 600; }
.highlight-text { color: #38bdf8; font-weight: 600; }

@media (max-width: 900px) {
    .stat-grid, .steps { grid-template-columns: repeat(2, 1fr); }
}
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
_DEFAULTS = {
    "predictions": None,
    "uploaded_data": None,
    "prediction_results": None,
    "actual_labels_available": False,
    "current_page": "Home",
}
for _key, _value in _DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _value


# ============================================================
# NAVIGATION
# ============================================================
NAV_ITEMS = [
    ("Home", "🏠 Home"),
    ("Upload", "📤 Upload & Detect"),
    ("Live", "📡 Live Monitor"),
    ("LaptopLive", "💻 Laptop Live"),
    ("Results", "📊 Analytics & Results"),
    ("About", "ℹ️ About System"),
]


def go_to(page):
    """Navigation callback. Also stops any running live stream."""
    st.session_state.current_page = page
    st.session_state["lm_streaming"] = False


st.markdown(
    '<div class="brand-bar">'
    '<div class="brand">'
    '<div><div class="brand-title">NIDS Platform</div>'
    '<div class="brand-sub">Network Intrusion Detection · UNSW-NB15 · Random Forest</div></div></div>'
    '<div class="status-chip"><span class="dot"></span>System online</div>'
    '</div>',
    unsafe_allow_html=True,
)

nav_cols = st.columns(len(NAV_ITEMS))
for col, (page_key, label) in zip(nav_cols, NAV_ITEMS):
    with col:
        st.button(
            label,
            key=f"nav_{page_key}",
            use_container_width=True,
            type="primary" if st.session_state.current_page == page_key else "secondary",
            on_click=go_to,
            args=(page_key,),
        )

st.markdown("---")


# ============================================================
# ABOUT PAGE
# ============================================================
def render_about():
    st.title("ℹ️ About This System")

    st.markdown(
        '<div class="hero"><p>A machine-learning Network Intrusion Detection System that '
        'classifies network flows as benign or malicious, explains the results with analytics, '
        'and can replay traffic as a live monitoring feed.</p></div>',
        unsafe_allow_html=True,
    )

    stats = [
        ("Accuracy", "87.11%", "#818cf8"),
        ("Precision", "81.67%", "#38bdf8"),
        ("Recall", "98.77%", "#34d399"),
        ("F1-Score", "89.41%", "#f472b6"),
    ]
    st.markdown(
        '<div class="stat-grid">'
        + "".join(
            f'<div class="stat" style="--c:{c}"><div class="v">{v}</div><div class="l">{l}</div></div>'
            for l, v, c in stats
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        st.markdown(
            '<div class="card"><h4>🧠 Model Architecture</h4>'
            "<p>The core engine is a <b>Random Forest classifier</b> of 200 decision trees "
            "(balanced subsample class weights, sqrt feature sampling). The ensemble is robust to "
            "overfitting and fast enough to score flows in near real time.</p>"
            '<p><span class="chip">200 trees</span><span class="chip">Gini</span>'
            '<span class="chip">Bootstrap</span><span class="chip">ROC-AUC 0.980</span></p></div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="card"><h4>🗂️ Dataset</h4>'
            "<p>Trained on <b>UNSW-NB15</b>, a hybrid of real modern normal activity and synthetic "
            "contemporary attack behaviour (Fuzzers, DoS, Exploits, Reconnaissance, Backdoor and more).</p>"
            '<p><span class="chip">Numerical features</span><span class="chip">proto</span>'
            '<span class="chip">service</span><span class="chip">state</span></p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### 🔄 How to Use")
    st.markdown(
        '<div class="steps">'
        '<div class="step"><div class="n">1</div><b>Upload</b><p>Open <b>Upload &amp; Detect</b> and add a network traffic CSV.</p></div>'
        '<div class="step"><div class="n">2</div><b>Detect</b><p>The pipeline preprocesses the data and classifies every flow.</p></div>'
        '<div class="step"><div class="n">3</div><b>Monitor</b><p>Use <b>Live Monitor</b> to replay traffic as a real-time feed with alerts.</p></div>'
        '<div class="step"><div class="n">4</div><b>Analyse</b><p>Review charts and download reports in <b>Analytics &amp; Results</b>.</p></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="notice"><b>⚠️ Limitations:</b> trained and tested on UNSW-NB15 only. Its official '
        "train/test split has a known distribution shift, and the model favours recall over precision "
        "(some false alarms). For education and research, not production security.</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<p style="margin-top:16px">'
        '<span class="chip">Python</span><span class="chip">scikit-learn</span>'
        '<span class="chip">pandas</span><span class="chip">Streamlit</span><span class="chip">Plotly</span></p>',
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE ROUTING
# ============================================================
page = st.session_state.current_page

if page == "Home":
    from pages import Home
    Home.show()

elif page == "Upload":
    from pages import Upload_Detection
    Upload_Detection.show()

elif page == "Live":
    from pages import Live_Monitor
    Live_Monitor.show()

elif page == "LaptopLive":
    from pages import laptop_live_network_monitor
    laptop_live_network_monitor.main()

elif page == "Results":
    from pages import Results_Analytics
    Results_Analytics.show()

elif page == "About":
    render_about()

st.markdown(
    '<div class="app-footer">NIDS Platform · UNSW-NB15 · Random Forest · '
    "For educational and research use</div>",
    unsafe_allow_html=True,
)