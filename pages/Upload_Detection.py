from pathlib import Path
import textwrap

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from scipy import sparse

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

def apply_design():
    st.markdown("""
    <style>
    .stApp {
        background: radial-gradient(circle at 5% 0%, rgba(40, 40, 40, 0.2), transparent 35%),
                    radial-gradient(circle at 95% 10%, rgba(30, 30, 30, 0.15), transparent 35%),
                    #000000;
        color: #ffffff;
    }
    .block-container {
        max-width: 1450px;
        padding: 2rem 1rem 4rem;
    }
    .page-header {
        padding: 32px 0 25px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.15);
        margin-bottom: 30px;
    }
    .page-eyebrow {
        color: #e0e0e0;
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 12px;
    }
    .page-title {
        color: #ffffff;
        font-size: clamp(2rem, 4vw, 3rem);
        font-weight: 850;
        letter-spacing: -1.5px;
        line-height: 1.2;
        margin-bottom: 12px;
    }
    .page-description {
        color: #f0f0f0;
        font-size: 1rem;
        line-height: 1.7;
        max-width: 750px;
    }
    .section-heading {
        font-size: 1.4rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 8px;
    }
    .section-subheading {
        color: #e8e8e8;
        font-size: 0.9rem;
        margin-bottom: 22px;
    }
    .instruction-panel {
        background: linear-gradient(120deg, rgba(30, 30, 30, 0.7), rgba(20, 20, 20, 0.9));
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 18px;
        padding: 26px;
        margin-bottom: 30px;
    }
    .instruction-title {
        color: #ffffff;
        font-size: 1.05rem;
        font-weight: 750;
        margin-bottom: 16px;
    }
    .instruction-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
    }
    .instruction-step {
        color: #e8e8e8;
        font-size: 0.86rem;
        line-height: 1.65;
        padding: 14px;
        border-radius: 11px;
        background: rgba(255, 255, 255, 0.08);
    }
    .instruction-step strong {
        display: block;
        color: #ffffff;
        margin-bottom: 6px;
    }
    .upload-panel {
        background: linear-gradient(145deg, rgba(25, 25, 25, 0.95), rgba(15, 15, 15, 0.98));
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 22px;
        padding: 32px;
        margin-bottom: 26px;
        box-shadow: 0 15px 45px rgba(0, 0, 0, 0.2);
    }
    .upload-title {
        color: #ffffff;
        font-size: 1.3rem;
        font-weight: 800;
        margin-bottom: 10px;
    }
    .upload-description {
        color: #e8e8e8;
        font-size: 0.9rem;
        line-height: 1.75;
        margin-bottom: 22px;
    }
    [data-testid="stFileUploader"] {
        background: rgba(50, 50, 50, 0.1);
        border: 1.5px dashed rgba(255, 255, 255, 0.3);
        border-radius: 16px;
        padding: 20px;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #f0f0f0;
        background: rgba(60, 60, 60, 0.15);
    }
    [data-testid="stFileUploader"] section { background: transparent; }
    [data-testid="stFileUploader"] label { color: #ffffff !important; }
    .file-card {
        background: rgba(20, 20, 20, 0.9);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 16px;
        padding: 22px;
        min-height: 115px;
    }
    .file-label {
        color: #e8e8e8;
        font-size: 0.8rem;
        font-weight: 700;
        margin-bottom: 14px;
    }
    .file-value {
        color: #ffffff;
        font-size: 1.2rem;
        font-weight: 800;
        overflow-wrap: anywhere;
    }
    .metric-card {
        background: linear-gradient(145deg, rgba(30, 30, 30, 0.96), rgba(20, 20, 20, 0.98));
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 18px;
        padding: 26px 22px;
        min-height: 145px;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.18);
    }
    .metric-card-label {
        color: #e8e8e8;
        font-size: 0.86rem;
        font-weight: 700;
        margin-bottom: 16px;
    }
    .metric-card-value {
        color: #ffffff;
        font-size: 2.1rem;
        font-weight: 850;
        letter-spacing: -1px;
    }
    .metric-card-note {
        color: #d0d0d0;
        font-size: 0.78rem;
        margin-top: 10px;
    }
    .metric-purple { border-left: 4px solid #888888; }
    .metric-green { border-left: 4px solid #999999; }
    .metric-red { border-left: 4px solid #777777; }
    .metric-cyan { border-left: 4px solid #aaaaaa; }
    .success-panel {
        background: linear-gradient(120deg, rgba(50, 50, 50, 0.25), rgba(20, 20, 20, 0.95));
        border: 1px solid rgba(255, 255, 255, 0.3);
        border-radius: 18px;
        padding: 28px;
        margin: 28px 0;
    }
    .success-title {
        color: #f5f5f5;
        font-size: 1.55rem;
        font-weight: 850;
        margin-bottom: 10px;
    }
    .success-description {
        color: #e8e8e8;
        font-size: 0.9rem;
    }
    .empty-panel {
        background: rgba(20, 20, 20, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 18px;
        padding: 40px 28px;
        text-align: center;
    }
    .empty-title {
        color: #ffffff;
        font-size: 1.25rem;
        font-weight: 800;
        margin-bottom: 12px;
    }
    .empty-description {
        color: #e8e8e8;
        font-size: 0.9rem;
        line-height: 1.75;
    }
    .format-panel {
        background: rgba(20, 20, 20, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        padding: 26px;
    }
    .format-code {
        color: #f5f5f5;
        font-family: monospace;
        font-size: 0.85rem;
        line-height: 2.1;
        overflow-wrap: anywhere;
    }
    .stButton button {
        min-height: 52px;
        border-radius: 12px;
        font-weight: 750;
        transition: all 0.2s ease;
    }
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.3);
    }
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stAlert"] { border-radius: 12px; }
    .page-footer {
        border-top: 1px solid rgba(255, 255, 255, 0.12);
        margin-top: 48px;
        padding-top: 24px;
        text-align: center;
        color: #a0a0a0;
        font-size: 0.82rem;
        line-height: 1.85;
    }
    @media(max-width: 800px) {
        .instruction-grid { grid-template-columns: repeat(2, 1fr); }
        .upload-panel { padding: 22px; }
    }
    @media(max-width: 500px) {
        .instruction-grid { grid-template-columns: 1fr; }
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_model_and_preprocessor():
    try:
        model_file = MODEL_DIR / "random_forest_ids.joblib"
        preprocessor_file = MODEL_DIR / "preprocessor.joblib"
        if not model_file.exists():
            st.error(f"Model file not found: {model_file}")
            return None, None
        if not preprocessor_file.exists():
            st.error(f"Preprocessor file not found: {preprocessor_file}")
            return None, None
        model = joblib.load(model_file)
        preprocessor = joblib.load(preprocessor_file)
        return model, preprocessor
    except Exception as error:
        st.error(f"Error loading model: {error}")
        return None, None

def prepare_features(df, preprocessor):
    df = df.copy()
    actual_labels = None
    if "label" in df.columns:
        actual_labels = pd.to_numeric(df["label"], errors="coerce")
    expected_features = list(preprocessor.feature_names_in_)
    df = df.drop(columns=["id", "attack_cat", "label"], errors="ignore")
    numerical_features = []
    categorical_features = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "numerical":
            numerical_features = list(columns)
        elif name == "categorical":
            categorical_features = list(columns)
    missing_columns = [col for col in expected_features if col not in df.columns]
    if missing_columns:
        st.warning(f"{len(missing_columns)} expected features are missing. The preprocessing pipeline will handle missing values.")
    X = df.reindex(columns=expected_features).copy()
    for column in numerical_features:
        X[column] = pd.to_numeric(X[column], errors="coerce")
    X[numerical_features] = X[numerical_features].replace([np.inf, -np.inf], np.nan)
    for column in categorical_features:
        X[column] = X[column].astype("object")
    return X, actual_labels

def transform_features(X, preprocessor):
    X_processed = preprocessor.transform(X)
    X_processed = sparse.csr_matrix(X_processed, dtype=np.float32)
    return X_processed

def predict_traffic(model, X_processed):
    predictions = model.predict(X_processed)
    probabilities = model.predict_proba(X_processed)
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("The loaded model does not contain the attack class (1).")
    attack_index = classes.index(1)
    attack_probabilities = probabilities[:, attack_index]
    confidence = np.max(probabilities, axis=1)
    return predictions, attack_probabilities, confidence

def create_prediction_report(original_df, predictions, attack_probabilities, confidence, actual_labels=None):
    results = original_df.copy()
    results["predicted_label"] = predictions
    results["prediction"] = np.where(predictions == 1, "Attack", "Benign")
    results["attack_probability"] = attack_probabilities
    results["confidence"] = confidence
    if actual_labels is not None:
        results["actual_label"] = actual_labels.to_numpy()
        results["actual_class"] = actual_labels.map({0: "Benign", 1: "Attack"}).to_numpy()
    return results

def show_page_header():
    st.html(textwrap.dedent("""
        <div class="page-header">
            <div class="page-eyebrow">NETWORK SECURITY / TRAFFIC ANALYSIS</div>
            <div class="page-title">Upload & Detection</div>
            <div class="page-description">
                Upload your network traffic dataset and let the machine learning detection engine
                identify suspicious activities and potential threats.
            </div>
        </div>
    """))

def show_instructions():
    st.html(textwrap.dedent("""
        <div class="instruction-panel">
            <div class="instruction-title">How detection works</div>
            <div class="instruction-grid">
                <div class="instruction-step"><strong>01 / Upload</strong>Select your network traffic CSV dataset.</div>
                <div class="instruction-step"><strong>02 / Validate</strong>Review the uploaded records and features.</div>
                <div class="instruction-step"><strong>03 / Analyze</strong>Run the trained Random Forest model.</div>
                <div class="instruction-step"><strong>04 / Results</strong>Explore predictions and download reports.</div>
            </div>
        </div>
    """))

def show_metric_card(title, value, color, description):
    st.html(textwrap.dedent(f"""
        <div class="metric-card {color}">
            <div class="metric-card-label">{title}</div>
            <div class="metric-card-value">{value}</div>
            <div class="metric-card-note">{description}</div>
        </div>
    """))

def show_file_information(uploaded_file, df):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.html(textwrap.dedent(f"""
            <div class="file-card"><div class="file-label">FILE NAME</div><div class="file-value">{uploaded_file.name}</div></div>
        """))
    with col2:
        st.html(textwrap.dedent(f"""
            <div class="file-card"><div class="file-label">TOTAL RECORDS</div><div class="file-value">{len(df):,}</div></div>
        """))
    with col3:
        st.html(textwrap.dedent(f"""
            <div class="file-card"><div class="file-label">TOTAL FEATURES</div><div class="file-value">{len(df.columns):,}</div></div>
        """))

def show_detection_summary(predictions):
    total_records = len(predictions)
    benign_count = int(np.sum(predictions == 0))
    attack_count = int(np.sum(predictions == 1))
    benign_percentage = benign_count / total_records * 100 if total_records else 0
    attack_percentage = attack_count / total_records * 100 if total_records else 0
    st.html(textwrap.dedent("""
        <div class="success-panel">
            <div class="success-title">Detection completed successfully</div>
            <div class="success-description">Your network traffic has been analyzed. Review the classification summary below.</div>
        </div>
    """))
    col1, col2, col3 = st.columns(3)
    with col1:
        show_metric_card("TOTAL RECORDS", f"{total_records:,}", "metric-purple", "Records successfully analyzed")
    with col2:
        show_metric_card("BENIGN TRAFFIC", f"{benign_count:,}", "metric-green", f"{benign_percentage:.2f}% of all records")
    with col3:
        show_metric_card("SUSPICIOUS TRAFFIC", f"{attack_count:,}", "metric-red", f"{attack_percentage:.2f}% of all records")
    st.markdown("#### Traffic Classification Distribution")
    st.progress(benign_count / total_records if total_records else 0, text=f"Benign traffic: {benign_percentage:.2f}%")
    st.progress(attack_count / total_records if total_records else 0, text=f"Malicious traffic: {attack_percentage:.2f}%")

def show_expected_format():
    st.html(textwrap.dedent("""
        <div class="format-panel">
            <div class="section-heading">Expected CSV structure</div>
            <div class="section-subheading">Your dataset should contain features compatible with the UNSW-NB15 training pipeline.</div>
            <div class="format-code">dur, spkts, dpkts, sbytes, dbytes<br>proto, service, state<br>...additional network traffic features</div>
        </div>
    """))
    with st.expander("View supported feature descriptions"):
        st.markdown("""
        | Feature | Description |
        |---|---|
        | dur | Network flow duration |
        | spkts | Source packets |
        | dpkts | Destination packets |
        | sbytes | Source bytes |
        | dbytes | Destination bytes |
        | proto | Network protocol |
        | service | Network service |
        | state | Connection state |
        **Optional columns:**
        - `label`: Actual class (0 = Benign, 1 = Attack).
        - `attack_cat`: Attack category, used for reference.
        - `id`: Record identifier, ignored during prediction.
        """)

def show():
    apply_design()
    show_page_header()
    show_instructions()
    st.markdown('<div class="section-heading">Dataset upload</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subheading">Choose a CSV file containing network traffic records.</div>', unsafe_allow_html=True)
    st.html(textwrap.dedent("""
        <div class="upload-panel">
            <div class="upload-title">Upload network traffic dataset</div>
            <div class="upload-description">Select a CSV file from your computer. Your file will be processed using the saved preprocessing pipeline and trained model.</div>
        </div>
    """))
    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"], help="Upload a CSV containing network traffic features.", key="network_csv_upload")
    if uploaded_file is None:
        st.html(textwrap.dedent("""
            <div class="empty-panel">
                <div class="empty-title">No dataset selected</div>
                <div class="empty-description">Upload your network traffic CSV file to begin the intrusion detection process.<br><br>Supported format: CSV</div>
            </div>
        """))
        st.markdown("---")
        show_expected_format()
        st.markdown('<div class="page-footer">Network Intrusion Detection System<br>Machine Learning Based Network Traffic Analysis</div>', unsafe_allow_html=True)
        return
    try:
        df = pd.read_csv(uploaded_file, low_memory=False)
        df.columns = df.columns.str.strip()
        df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
        if df.empty:
            st.error("The uploaded CSV contains no records.")
            return
        if len(df.columns) == 0:
            st.error("The uploaded CSV contains no usable columns.")
            return
        st.markdown("---")
        st.markdown('<div class="section-heading">File information</div>', unsafe_allow_html=True)
        show_file_information(uploaded_file, df)
        st.markdown("---")
        st.markdown('<div class="section-heading">Dataset preview</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-subheading">Review the first records before running detection.</div>', unsafe_allow_html=True)
        st.dataframe(df.head(10), width="stretch", height=350)
        required_cols = ["dur", "spkts", "dpkts", "sbytes", "dbytes"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            st.warning("Some common UNSW-NB15 features are missing: " + ", ".join(missing_cols) + ". The preprocessing pipeline will align the dataset with the model's expected features.")
        else:
            st.success("The common network traffic features are present.")
        st.markdown("---")
        st.markdown('<div class="section-heading">Run intrusion detection</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-subheading">Start the machine learning analysis of your dataset.</div>', unsafe_allow_html=True)
        if st.button("Run Network Detection", type="primary", width="stretch", key="run_network_detection"):
            try:
                with st.spinner("Loading trained model and preprocessing pipeline..."):
                    model, preprocessor = load_model_and_preprocessor()
                    if model is None or preprocessor is None:
                        st.error("Unable to load the trained model. Please check the models directory.")
                        return
                with st.spinner("Preparing network traffic features..."):
                    X, actual_labels = prepare_features(df, preprocessor)
                with st.spinner("Transforming dataset..."):
                    X_processed = transform_features(X, preprocessor)
                with st.spinner("Analyzing network traffic..."):
                    predictions, attack_probabilities, confidence = predict_traffic(model, X_processed)
                with st.spinner("Generating prediction report..."):
                    results = create_prediction_report(df, predictions, attack_probabilities, confidence, actual_labels)
                st.session_state.uploaded_data = df
                st.session_state.predictions = predictions
                st.session_state.prediction_results = results
                st.session_state.actual_labels_available = actual_labels is not None
                st.session_state.detection_filename = uploaded_file.name
                st.session_state.detection_completed = True
                st.rerun()
            except Exception as error:
                st.error(f"Detection failed: {str(error)}")
                st.info("Please verify that your CSV file contains compatible network traffic features and that the trained model is available.")
        if st.session_state.get("detection_completed", False):
            results = st.session_state.get("prediction_results")
            predictions = st.session_state.get("predictions")
            if results is not None and predictions is not None and st.session_state.get("detection_filename") == uploaded_file.name:
                st.markdown("---")
                show_detection_summary(predictions)
                st.markdown("<br>", unsafe_allow_html=True)
                col1, col2, col3 = st.columns([1, 1.5, 1])
                with col2:
                    if st.button("View Detailed Analytics", type="primary", width="stretch", key="goto_results"):
                        st.session_state.current_page = "Results"
                        st.rerun()
    except Exception as error:
        st.error(f"Unable to process uploaded file: {str(error)}")
        st.info("Please upload a valid CSV file.")
    st.markdown('<div class="page-footer">Network Intrusion Detection System<br>Secure Analysis | Machine Learning | Network Intelligence</div>', unsafe_allow_html=True)
