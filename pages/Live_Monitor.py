import io
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import sparse

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_FILE = PROJECT_DIR / "models" / "random_forest_ids.joblib"
PREPROCESSOR_FILE = PROJECT_DIR / "models" / "preprocessor.joblib"
DEFAULT_STREAM = PROJECT_DIR / "dataset" / "UNSW_NB15_testing-set.csv"

FEED_COLUMNS = ["id", "proto", "service", "state", "dur", "sbytes", "dbytes"]
ALERT_COLUMNS = ["time", "id", "proto", "service", "attack_prob", "severity"]
TIMELINE_WINDOW = 60
SEVERITY_COLORS = {"Critical": "#991b1b", "High": "#c2410c", "Medium": "#a16207"}

PAGE_CSS = """
<style>
.lm-badge {
    display: inline-flex; align-items: center; gap: 8px; padding: 8px 18px;
    border-radius: 999px; font-size: .8rem; font-weight: 800; letter-spacing: 1.2px;
    border: 1px solid; float: right; margin-top: 12px;
}
.lm-dot { width: 9px; height: 9px; border-radius: 50%; background: currentColor; }
.lm-badge.live { color: #ffffff; background: rgba(255, 255, 255, 0.15); border-color: rgba(255, 255, 255, 0.4); }
.lm-badge.live .lm-dot { animation: lm-pulse 1.3s infinite; }
.lm-badge.paused { color: #f0f0f0; background: rgba(200, 200, 200, 0.12); border-color: rgba(200, 200, 200, 0.4); }
.lm-badge.idle { color: #d0d0d0; background: rgba(128, 128, 128, 0.12); border-color: rgba(128, 128, 128, 0.35); }
.lm-badge.done { color: #e8e8e8; background: rgba(144, 144, 144, 0.12); border-color: rgba(144, 144, 144, 0.45); }
@keyframes lm-pulse {
    0% { box-shadow: 0 0 0 0 rgba(255, 255, 255, .3); }
    100% { box-shadow: 0 0 0 10px rgba(255, 255, 255, 0); }
}
.lm-section { font-size: 1.1rem; font-weight: 700; color: #ffffff; margin: .3rem 0 .6rem; }
</style>
"""

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_FILE)
    preprocessor = joblib.load(PREPROCESSOR_FILE)
    try:
        model.set_params(n_jobs=1)
    except Exception:
        pass
    return model, preprocessor

def _clean_columns(df):
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).str.match(r"^Unnamed")]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    return df.reset_index(drop=True)

@st.cache_data(show_spinner="Loading traffic data...")
def load_default_stream(path):
    return _clean_columns(pd.read_csv(path, low_memory=False))

@st.cache_data(show_spinner="Loading traffic data...")
def load_uploaded_stream(file_bytes):
    return _clean_columns(pd.read_csv(io.BytesIO(file_bytes), low_memory=False))

def predict_attack_probability(batch, model, preprocessor):
    expected = list(preprocessor.feature_names_in_)
    numerical, categorical = [], []
    for name, _, cols in preprocessor.transformers_:
        if name == "numerical":
            numerical = list(cols)
        elif name == "categorical":
            categorical = list(cols)
    X = batch.drop(columns=["id", "attack_cat", "label"], errors="ignore")
    X = X.reindex(columns=expected).copy()
    for col in numerical:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X[numerical] = X[numerical].replace([np.inf, -np.inf], np.nan)
    for col in categorical:
        X[col] = X[col].astype("object")
    X_proc = sparse.csr_matrix(preprocessor.transform(X), dtype=np.float32)
    proba = model.predict_proba(X_proc)
    return proba[:, list(model.classes_).index(1)]

def severity_of(prob, is_attack):
    if not is_attack:
        return "-"
    if prob >= 0.95:
        return "Critical"
    if prob >= 0.85:
        return "High"
    return "Medium"

def reset_state():
    ss = st.session_state
    ss.lm_pos = 0
    ss.lm_streaming = False
    ss.lm_feed = pd.DataFrame()
    ss.lm_alerts = []
    ss.lm_timeline = []
    ss.lm_counts = dict(total=0, attacks=0, crit=0, tp=0, fp=0, tn=0, fn=0)
    ss.lm_tick = 0

def status_badge(state):
    label, css = {
        "live": ("LIVE", "live"),
        "paused": ("PAUSED", "paused"),
        "idle": ("READY", "idle"),
        "done": ("COMPLETE", "done"),
    }[state]
    return f'<span class="lm-badge {css}"><span class="lm-dot"></span>{label}</span>'

def style_feed(df):
    def row_style(row):
        color = SEVERITY_COLORS.get(row.get("severity"))
        if color:
            return [f"background-color: {color}; color: #fff"] * len(row)
        return [""] * len(row)
    df = df.copy()
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    df = df.reset_index(drop=True)
    styler = df.style.apply(row_style, axis=1)
    if "attack_prob" in df.columns:
        styler = styler.format({"attack_prob": "{:.1%}"})
    return styler

def dark_layout(fig, height):
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=30, b=10),
        font=dict(family="Inter, sans-serif", color="#cbd5e1"),
        legend=dict(orientation="h", y=1.15, x=0),
    )
    return fig

def render(ph, has_labels):
    ss = st.session_state
    c = ss.lm_counts
    with ph["kpi"].container():
        cols = st.columns(5 if has_labels else 4)
        cols[0].metric("Flows analysed", f"{c['total']:,}")
        cols[1].metric("Alerts raised", f"{c['attacks']:,}")
        rate = c["attacks"] / c["total"] * 100 if c["total"] else 0
        cols[2].metric("Alert rate", f"{rate:.1f}%")
        cols[3].metric("High / Critical", f"{c['crit']:,}")
        if has_labels:
            real_attacks = c["tp"] + c["fn"]
            det = c["tp"] / real_attacks * 100 if real_attacks else 0
            cols[4].metric("Detection rate", f"{det:.1f}%",
                           help=f"Missed attacks: {c['fn']:,} · False alarms: {c['fp']:,}")
    tl = ss.lm_timeline[-TIMELINE_WINDOW:]
    uid = time.time_ns()
    with ph["charts"].container():
        left, right = st.columns([2, 1])
        with left:
            st.markdown('<div class="lm-section">Traffic timeline</div>', unsafe_allow_html=True)
            if tl:
                t = pd.DataFrame(tl)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=t["tick"], y=t["benign"], name="Benign", mode="lines",
                                         fill="tozeroy", line=dict(color="#22c55e", width=2)))
                fig.add_trace(go.Scatter(x=t["tick"], y=t["attack"], name="Attack", mode="lines",
                                         fill="tozeroy", line=dict(color="#ef4444", width=2)))
                fig.update_layout(hovermode="x unified", xaxis_title="Tick", yaxis_title="Flows")
                st.plotly_chart(dark_layout(fig, 300), width="stretch", key=f"lm_tl_{uid}")
            else:
                st.info("Press ▶ Start to begin monitoring.")
        with right:
            st.markdown('<div class="lm-section">Verdict split</div>', unsafe_allow_html=True)
            benign = c["total"] - c["attacks"]
            if c["total"]:
                fig = go.Figure(go.Pie(
                    labels=["Benign", "Attack"], values=[benign, c["attacks"]], hole=0.65,
                    marker=dict(colors=["#22c55e", "#ef4444"]), textinfo="percent",
                    sort=False))
                fig.add_annotation(text=f"{c['total']:,}<br>flows", showarrow=False,
                                   font=dict(size=15, color="#e2e8f0"))
                fig.update_layout(showlegend=True)
                st.plotly_chart(dark_layout(fig, 300), width="stretch", key=f"lm_pie_{uid}")
            else:
                st.caption("Waiting for traffic...")
    with ph["tables"].container():
        left, right = st.columns([3, 2])
        with left:
            st.markdown('<div class="lm-section">Live traffic feed</div>', unsafe_allow_html=True)
            if ss.lm_feed.empty:
                st.caption("No traffic yet.")
            else:
                feed = ss.lm_feed.tail(15).iloc[::-1].copy()
                feed = feed.loc[:, ~pd.Index(feed.columns).duplicated()]
                feed = feed.reset_index(drop=True)
                st.dataframe(style_feed(feed), width="stretch", hide_index=True, height=430)
        with right:
            st.markdown('<div class="lm-section">Alert log</div>', unsafe_allow_html=True)
            if ss.lm_alerts:
                st.dataframe(pd.DataFrame(ss.lm_alerts[-30:][::-1]),
                             width="stretch", hide_index=True, height=430)
            else:
                st.caption("No alerts yet.")

def show():
    ss = st.session_state
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    if "lm_pos" not in ss:
        reset_state()
    head_l, head_r = st.columns([4, 1])
    with head_l:
        st.title("Live Network Monitor")
        st.caption("Traffic is replayed flow by flow through the trained Random Forest and scored as it arrives.")
    badge_ph = head_r.empty()
    if not MODEL_FILE.exists() or not PREPROCESSOR_FILE.exists():
        st.error("Model files not found in `models/`. Run `preprocessing.py` and `trainmodel.py` first.")
        return
    model, preprocessor = load_artifacts()
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.5, 1, 1.2, 1.2, 1.5])
        source = c1.radio("Traffic source", ["UNSW-NB15 test set", "Upload CSV"], key="lm_source")
        shuffle = c2.checkbox("Shuffle rows", value=True, key="lm_shuffle",
                              help="Mixes attacks and benign flows so the demo is lively.")
        batch_size = c3.slider("Flows per tick", 1, 50, 10, key="lm_batch")
        delay = c4.slider("Seconds per tick", 0.1, 2.0, 0.5, 0.1, key="lm_delay")
        threshold = c5.slider("Alert threshold", 0.05, 0.99, 0.50, 0.01, key="lm_threshold",
                              help="Higher = fewer false alarms but more missed attacks.")
        c3.caption(f"≈ {batch_size / delay:.0f} flows / second")
        uploaded = None
        if source == "Upload CSV":
            uploaded = st.file_uploader("Traffic CSV", type="csv", key="lm_upload")
    if source == "Upload CSV":
        if uploaded is None:
            badge_ph.markdown(status_badge("idle"), unsafe_allow_html=True)
            st.info("Upload a CSV file to start monitoring.")
            return
        stream_df = load_uploaded_stream(uploaded.getvalue())
        stream_id = f"upload:{uploaded.name}:{len(stream_df)}"
    else:
        if not DEFAULT_STREAM.exists():
            st.error(f"Dataset not found: `{DEFAULT_STREAM}`")
            return
        stream_df = load_default_stream(str(DEFAULT_STREAM))
        stream_id = "default"
    stream_id += f":{shuffle}"
    if ss.get("lm_stream_id") != stream_id:
        reset_state()
        ss.lm_stream_id = stream_id
    if shuffle:
        stream_df = stream_df.sample(frac=1, random_state=42).reset_index(drop=True)
    total_rows = len(stream_df)
    has_labels = "label" in stream_df.columns
    b1, b2, b3, b4 = st.columns([1, 1, 1, 4])
    if b1.button("▶ Start", type="primary", width="stretch", key="lm_start"):
        if ss.lm_pos >= total_rows:
            reset_state()
        ss.lm_streaming = True
    if b2.button("⏸ Pause", width="stretch", key="lm_pause"):
        ss.lm_streaming = False
    if b3.button("↺ Reset", width="stretch", key="lm_reset"):
        reset_state()
        st.rerun()
    b4.progress(min(ss.lm_pos / total_rows, 1.0), text=f"{ss.lm_pos:,} / {total_rows:,} flows processed")
    def current_state():
        if ss.lm_streaming:
            return "live"
        if ss.lm_pos >= total_rows:
            return "done"
        return "paused" if ss.lm_pos > 0 else "idle"
    badge_ph.markdown(status_badge(current_state()), unsafe_allow_html=True)
    ph = {"kpi": st.empty(), "charts": st.empty(), "tables": st.empty()}
    render(ph, has_labels)
    while ss.lm_streaming and ss.lm_pos < total_rows:
        pos = ss.lm_pos
        batch = stream_df.iloc[pos: pos + batch_size]
        probs = predict_attack_probability(batch, model, preprocessor)
        is_attack = probs >= threshold
        rows = batch[[c for c in FEED_COLUMNS if c in batch.columns]].reset_index(drop=True)
        rows.insert(0, "time", datetime.now().strftime("%H:%M:%S"))
        rows["attack_prob"] = np.round(probs, 4)
        rows["verdict"] = np.where(is_attack, "ATTACK", "Benign")
        rows["severity"] = [severity_of(p, a) for p, a in zip(probs, is_attack)]
        if "attack_cat" in batch.columns:
            rows["actual_cat"] = batch["attack_cat"].to_numpy()
        ss.lm_feed = (
            rows.reset_index(drop=True)
            if ss.lm_feed.empty
            else pd.concat([ss.lm_feed, rows], ignore_index=True, sort=False).tail(200).reset_index(drop=True)
        )
        for rec in rows[rows["verdict"] == "ATTACK"].to_dict("records"):
            ss.lm_alerts.append({k: rec[k] for k in ALERT_COLUMNS if k in rec})
        n_attack = int(is_attack.sum())
        counts = ss.lm_counts
        counts["total"] += len(batch)
        counts["attacks"] += n_attack
        counts["crit"] += int(rows["severity"].isin(["Critical", "High"]).sum())
        if has_labels:
            actual = (pd.to_numeric(batch["label"], errors="coerce").fillna(0).astype(int).to_numpy())
            counts["tp"] += int(((actual == 1) & is_attack).sum())
            counts["fp"] += int(((actual == 0) & is_attack).sum())
            counts["tn"] += int(((actual == 0) & ~is_attack).sum())
            counts["fn"] += int(((actual == 1) & ~is_attack).sum())
        ss.lm_tick += 1
        ss.lm_timeline.append(dict(tick=ss.lm_tick, benign=len(batch) - n_attack, attack=n_attack))
        ss.lm_pos += len(batch)
        render(ph, has_labels)
        time.sleep(delay)
    if ss.lm_streaming and ss.lm_pos >= total_rows:
        ss.lm_streaming = False
        st.success("End of stream reached.")
    badge_ph.markdown(status_badge(current_state()), unsafe_allow_html=True)
    if ss.lm_alerts:
        st.download_button("Download alert log (CSV)",
                           pd.DataFrame(ss.lm_alerts).to_csv(index=False),
                           file_name="live_alerts.csv", mime="text/csv",
                           key="lm_download")
