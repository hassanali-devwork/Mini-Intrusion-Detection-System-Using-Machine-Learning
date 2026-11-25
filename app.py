import streamlit as st

st.set_page_config(
    page_title="Network Intrusion Detection System",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

[data-testid="stSidebar"], [data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] { display: none !important; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }

.stApp {
    background-color: #000000;
    background-image:
        radial-gradient(ellipse at 0% 0%, rgba(40, 40, 40, 0.3) 0px, transparent 50%),
        radial-gradient(ellipse at 100% 0%, rgba(30, 30, 30, 0.2) 0px, transparent 50%);
    background-attachment: fixed;
    color: #ffffff;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1280px; }

h1, h2, h3, h4 { font-weight: 700; letter-spacing: -0.3px; }
h1 {
    font-size: 2.4rem; margin-bottom: .4rem;
    background: linear-gradient(90deg, #ffffff 0%, #f5f5f5 55%, #ebebeb 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
h2, h3 { color: #f5f5f5; }
p, li { color: #f0f0f0; }
hr { border-color: rgba(255, 255, 255, 0.1); margin: 1.2rem 0; }

.brand-bar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 16px 24px; margin-bottom: 16px;
    background: rgba(20, 20, 20, 0.8);
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 16px; backdrop-filter: blur(14px);
}
.brand { display: flex; align-items: center; gap: 16px; }
.brand-logo {
    width: 48px; height: 48px; border-radius: 12px; font-size: 1.5rem;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, #333333, #555555);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5);
}
.brand-title { font-size: 1.2rem; font-weight: 800; color: #ffffff; line-height: 1.2; }
.brand-sub { font-size: .8rem; color: #d0d0d0; }
.status-chip {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 8px 16px; border-radius: 999px; font-size: .8rem; font-weight: 600;
    color: #ffffff; background: rgba(255, 255, 255, 0.1); border: 1px solid rgba(255, 255, 255, 0.3);
}
.status-chip .dot {
    width: 8px; height: 8px; border-radius: 50%; background: #ffffff;
    animation: pulse-white 1.8s infinite;
}
@keyframes pulse-white {
    0% { box-shadow: 0 0 0 0 rgba(255, 255, 255, .3); }
    100% { box-shadow: 0 0 0 9px rgba(255, 255, 255, 0); }
}

.stButton > button, .stDownloadButton > button {
    background: rgba(30, 30, 30, 0.8); color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.2); border-radius: 12px;
    padding: .6rem 1.1rem; font-weight: 600; letter-spacing: .3px;
    transition: all .25s ease; backdrop-filter: blur(10px);
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: rgba(60, 60, 60, 0.9); border-color: rgba(255, 255, 255, 0.4);
    color: #ffffff; transform: translateY(-2px); box-shadow: 0 8px 22px rgba(0, 0, 0, 0.3);
}
.stButton > button:active { transform: translateY(0); }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #404040 0%, #606060 100%);
    border: none; color: #ffffff; box-shadow: 0 6px 20px rgba(0, 0, 0, 0.4);
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {
    filter: brightness(1.2); box-shadow: 0 10px 26px rgba(0, 0, 0, 0.5);
}

[data-testid="stMetric"] {
    background: rgba(20, 20, 20, 0.8); border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 14px; padding: 16px 20px; backdrop-filter: blur(10px);
}
[data-testid="stMetricLabel"] { color: #d0d0d0; font-weight: 500; }
[data-testid="stMetricValue"] { color: #ffffff; font-weight: 800; }

[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 16px; }
[data-testid="stDataFrame"] {
    border: 1px solid rgba(255, 255, 255, 0.15); border-radius: 12px; overflow: hidden;
}
[data-testid="stFileUploader"] section {
    background: rgba(20, 20, 20, 0.8); border: 1.5px dashed rgba(255, 255, 255, 0.3);
    border-radius: 14px;
}
[data-testid="stExpander"] {
    background: rgba(20, 20, 20, 0.75); border: 1px solid rgba(255, 255, 255, 0.15); border-radius: 12px;
}
.stTabs [data-baseweb="tab"] { font-weight: 600; }
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, .3); border-radius: 8px; }

.card {
    background: rgba(20, 20, 20, 0.8); border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 16px; padding: 24px; backdrop-filter: blur(12px); height: 100%;
}
.card h4 { margin: 0 0 .8rem 0; color: #f5f5f5; font-size: 1.1rem; }
.card p, .card li { font-size: .95rem; line-height: 1.7; color: #d0d0d0; margin: 0 0 .5rem 0; }
.hero {
    padding: 32px 36px; border-radius: 20px; margin-bottom: 20px;
    background: linear-gradient(135deg, rgba(40, 40, 40, 0.4), rgba(30, 30, 30, 0.3));
    border: 1px solid rgba(255, 255, 255, 0.2);
}
.hero p { font-size: 1.1rem; color: #f0f0f0; max-width: 850px; margin: 0; }
.stat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 20px; }
.stat {
    background: rgba(20, 20, 20, 0.8); border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 16px; padding: 20px 24px; position: relative; overflow: hidden;
}
.stat::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--c); }
.stat .v { font-size: 2.2rem; font-weight: 800; color: var(--c); line-height: 1.1; }
.stat .l { font-size: .85rem; color: #d0d0d0; text-transform: uppercase; letter-spacing: 1px; margin-top: 6px; }
.steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 8px 0 20px; }
.step { background: rgba(20, 20, 20, 0.8); border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 16px; padding: 20px 24px; }
.step .n {
    width: 32px; height: 32px; border-radius: 50%; margin-bottom: 12px;
    display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: .95rem;
    background: linear-gradient(135deg, #404040, #606060); color: #ffffff;
}
.step b { color: #f5f5f5; }
.step p { font-size: .9rem; color: #d0d0d0; margin: .4rem 0 0 0; }
.chip {
    display: inline-block; padding: 5px 14px; margin: 4px 5px 4px 0; border-radius: 999px;
    font-size: .8rem; font-weight: 600; color: #f5f5f5;
    background: rgba(255, 255, 255, 0.1); border: 1px solid rgba(255, 255, 255, 0.25);
}
.notice {
    padding: 18px 24px; border-radius: 14px; font-size: .95rem; color: #fde68a;
    background: rgba(253, 230, 138, 0.1); border: 1px solid rgba(253, 230, 138, 0.3);
}
.app-footer { text-align: center; color: #808080; font-size: .85rem; margin-top: 2.5rem; }
.success-text { color: #10b981; font-weight: 600; }
.danger-text { color: #ef4444; font-weight: 600; }
.highlight-text { color: #ffffff; font-weight: 600; }

@media (max-width: 900px) {
    .stat-grid, .steps { grid-template-columns: repeat(2, 1fr); }
}
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)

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

NAV_ITEMS = [
    ("Home", "Home"),
    ("Upload", "Upload & Detect"),
    ("Live", "Live Monitor"),
    ("LaptopLive", "Laptop Live"),
    ("Results", "Analytics & Results"),
    ("About", "About System"),
]

def go_to(page):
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

def render_about():
    st.title("About This System")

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
            '<div class="card"><h4>Model Architecture</h4>'
            "<p>The core engine is a <b>Random Forest classifier</b> of 200 decision trees "
            "(balanced subsample class weights, sqrt feature sampling). The ensemble is robust to "
            "overfitting and fast enough to score flows in near real time.</p>"
            '<p><span class="chip">200 trees</span><span class="chip">Gini</span>'
            '<span class="chip">Bootstrap</span><span class="chip">ROC-AUC 0.980</span></p></div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="card"><h4>Dataset</h4>'
            "<p>Trained on <b>UNSW-NB15</b>, a hybrid of real modern normal activity and synthetic "
            "contemporary attack behaviour (Fuzzers, DoS, Exploits, Reconnaissance, Backdoor and more).</p>"
            '<p><span class="chip">Numerical features</span><span class="chip">proto</span>'
            '<span class="chip">service</span><span class="chip">state</span></p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### How to Use")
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
        '<div class="notice"><b>Limitations:</b> trained and tested on UNSW-NB15 only. Its official '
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