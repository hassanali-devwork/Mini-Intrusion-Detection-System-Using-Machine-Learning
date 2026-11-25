import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
import textwrap
from html import escape
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

def render_html(content):
    html_content = textwrap.dedent(str(content)).strip()
    st.markdown(html_content, unsafe_allow_html=True)

def apply_custom_design():
    st.markdown(textwrap.dedent("""
    <style>
    .stApp {
        background: radial-gradient(ellipse at 10% 0%, rgba(40, 40, 40, 0.2), transparent 40%),
                    radial-gradient(ellipse at 90% 20%, rgba(30, 30, 30, 0.15), transparent 40%),
                    #000000;
        color: #ffffff;
    }
    .block-container {
        padding: 2rem 1rem 3rem;
        max-width: 1500px;
    }
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        letter-spacing: -1.5px;
        color: #ffffff;
        margin-bottom: 6px;
    }
    .main-subtitle {
        font-size: 1.05rem;
        color: #f0f0f0;
        margin-bottom: 28px;
    }
    .section-title {
        font-size: 1.5rem;
        font-weight: 750;
        color: #ffffff;
        margin: 16px 0 6px;
    }
    .section-description {
        color: #e8e8e8;
        font-size: 0.92rem;
        margin-bottom: 22px;
    }
    .kpi-card {
        background: linear-gradient(145deg, rgba(30, 30, 30, 0.95), rgba(20, 20, 20, 0.95));
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 18px;
        padding: 26px 22px;
        min-height: 150px;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.2);
        transition: all 0.25s ease;
    }
    .kpi-card:hover {
        transform: translateY(-4px);
        border-color: rgba(255, 255, 255, 0.4);
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
    }
    .kpi-label {
        color: #e8e8e8;
        overflow-wrap: anywhere;
        word-break: break-word;
        font-size: 0.88rem;
        font-weight: 600;
        margin-bottom: 18px;
    }
    .kpi-value {
        color: #ffffff;
        font-size: 2.1rem;
        overflow-wrap: anywhere;
        word-break: break-word;
        font-weight: 800;
        letter-spacing: -1px;
    }
    .kpi-footer {
        color: #d0d0d0;
        font-size: 0.8rem;
        margin-top: 8px;
    }
    .purple { border-left: 4px solid #888888; }
    .green { border-left: 4px solid #999999; }
    .red { border-left: 4px solid #777777; }
    .cyan { border-left: 4px solid #aaaaaa; }
    .dashboard-panel {
        background: rgba(20, 20, 20, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 18px;
        padding: 22px;
    }
    .status-normal { color: #999999; font-weight: 700; }
    .status-attack { color: #888888; font-weight: 700; }
    .info-banner {
        background: rgba(50, 50, 50, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.25);
        border-radius: 12px;
        padding: 16px 20px;
        color: #f5f5f5;
        margin-bottom: 22px;
    }
    .download-card {
        background: linear-gradient(145deg, rgba(30, 30, 30, 0.95), rgba(20, 20, 20, 0.95));
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 16px;
        padding: 22px;
        min-height: 125px;
    }
    .download-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 10px;
    }
    .download-description {
        font-size: 0.86rem;
        color: #e8e8e8;
    }
    [data-testid="stMetric"] {
        background: rgba(30, 30, 30, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 14px;
        padding: 18px;
    }
    [data-testid="stMetricLabel"] { color: #e8e8e8 !important; }
    [data-testid="stMetricValue"] { color: #ffffff !important; }
    .stSelectbox label, .stTextInput label, .stMultiSelect label {
        color: #f5f5f5 !important;
        font-weight: 600;
    }
    .stDownloadButton button {
        border-radius: 11px;
        min-height: 46px;
        font-weight: 650;
        transition: all 0.2s ease;
    }
    .stDownloadButton button:hover { transform: translateY(-2px); }
    hr { border-color: rgba(255, 255, 255, 0.12); margin: 28px 0; }
    .stTabs [data-baseweb="tab"] { color: #e8e8e8; font-weight: 600; }
    .stTabs [aria-selected="true"] { color: #ffffff !important; }
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 12px;
        overflow: hidden;
    }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    </style>
    """), unsafe_allow_html=True)

def style_chart(fig, height=380):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial", color="#d0d0d0", size=12),
        title_font=dict(size=16, color="#f0f0f0"),
        margin=dict(l=20, r=20, t=55, b=30),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#d0d0d0")),
        hoverlabel=dict(bgcolor="#303030", bordercolor="#505050", font=dict(color="white"))
    )
    fig.update_xaxes(gridcolor="rgba(255, 255, 255, 0.1)", zerolinecolor="rgba(255, 255, 255, 0.15)")
    fig.update_yaxes(gridcolor="rgba(255, 255, 255, 0.1)", zerolinecolor="rgba(255, 255, 255, 0.15)")
    return fig

def create_kpi_card(title, value, color, description):
    render_html(f"""
    <div class="kpi-card {color}">
        <div class="kpi-label">{escape(str(title))}</div>
        <div class="kpi-value">{escape(str(value))}</div>
        <div class="kpi-footer">{escape(str(description))}</div>
    </div>
    """)

def section_header(title, description=""):
    render_html(f"""
        <div class="section-title">{escape(str(title))}</div>
        <div class="section-description">{escape(str(description))}</div>
    """)

def dataframe_to_csv(df):
    buffer = BytesIO()
    buffer.write(df.to_csv(index=False).encode("utf-8"))
    buffer.seek(0)
    return buffer

def show():
    apply_custom_design()
    render_html("""
    <div class="main-title">Security Analytics</div>
    <div class="main-subtitle">
        Network Intrusion Detection System
        <br>
        Monitor network traffic, analyze threats, and evaluate intrusion detection performance.
    </div>
    """)
    if "prediction_results" not in st.session_state or st.session_state.prediction_results is None:
        render_html("""
        <div class="info-banner">
            <b>No prediction data available</b>
            <br><br>
            Upload a network traffic dataset and run intrusion detection from the Upload & Detection page to view analytics here.
        </div>
        """)
        return
    results = st.session_state.prediction_results.copy()
    if results.empty:
        st.warning("The prediction results dataset is empty.")
        return
    if "predicted_label" not in results.columns:
        st.error("Missing required column: predicted_label")
        return
    predictions = results["predicted_label"].values
    total_records = len(results)
    benign_count = int(np.sum(predictions == 0))
    attack_count = int(np.sum(predictions == 1))
    other_count = total_records - benign_count - attack_count
    attack_percentage = attack_count / total_records * 100 if total_records > 0 else 0
    benign_percentage = benign_count / total_records * 100 if total_records > 0 else 0
    section_header("Prediction Overview", "A real-time snapshot of the analyzed network traffic.")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        create_kpi_card("Total Records", f"{total_records:,}", "purple", "Total analyzed network connections")
    with col2:
        create_kpi_card("Normal Traffic", f"{benign_count:,}", "green", f"{benign_percentage:.2f}% of total traffic")
    with col3:
        create_kpi_card("Malicious Traffic", f"{attack_count:,}", "red", f"{attack_percentage:.2f}% of total traffic")
    with col4:
        create_kpi_card("Attack Detection", f"{attack_percentage:.2f}%", "cyan", "Percentage classified as malicious")
    if other_count > 0:
        st.caption(f"Note: {other_count:,} records contain labels other than 0 or 1.")
    st.markdown("---")
    section_header("Traffic Analytics", "Visual insights into normal and malicious network activity.")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Traffic Classification")
        labels = ["Normal Traffic", "Malicious Traffic"]
        values = [benign_count, attack_count]
        fig_pie = go.Figure(
            data=[
                go.Pie(
                    labels=labels,
                    values=values,
                    hole=0.68,
                    marker=dict(colors=["#999999", "#777777"], line=dict(color="#000000", width=3)),
                    textinfo="percent",
                    textfont=dict(size=14, color="white"),
                    hovertemplate=("<b>%{label}</b><br>Records: %{value:,}<br>Percentage: %{percent}<extra></extra>")
                )
            ]
        )
        fig_pie.add_annotation(
            text=f"<b>{total_records:,}</b><br><span style='font-size:11px'>Records</span>",
            x=0.5, y=0.5, showarrow=False, font=dict(size=21, color="#f8fafc")
        )
        fig_pie = style_chart(fig_pie, 370)
        st.plotly_chart(fig_pie, width="stretch", config={"displayModeBar": False})
    with col2:
        st.markdown("#### Attack Probability Distribution")
        if "attack_probability" in results.columns:
            probability = pd.to_numeric(results["attack_probability"], errors="coerce").dropna()
            if not probability.empty:
                fig_hist = px.histogram(
                    x=probability, nbins=40,
                    labels={"x": "Attack Probability", "count": "Number of Records"},
                    color_discrete_sequence=["#888888"]
                )
                fig_hist.update_traces(marker_line_color="#aaaaaa", marker_line_width=1, opacity=0.85)
                fig_hist.update_layout(bargap=0.08, xaxis_range=[0, 1])
                fig_hist = style_chart(fig_hist, 370)
                st.plotly_chart(fig_hist, width="stretch", config={"displayModeBar": False})
            else:
                st.info("No valid probability values available.")
        else:
            st.info("Attack probability information is not available.")
    st.markdown("#### Network Traffic Breakdown")
    traffic_df = pd.DataFrame({
        "Traffic Type": ["Normal Traffic", "Malicious Traffic"],
        "Records": [benign_count, attack_count]
    })
    fig_bar = px.bar(
        traffic_df, x="Traffic Type", y="Records", color="Traffic Type",
        color_discrete_map={"Normal Traffic": "#999999", "Malicious Traffic": "#777777"},
        text="Records"
    )
    fig_bar.update_traces(
        textposition="outside", textfont=dict(color="#f8fafc", size=13), marker_line_width=0
    )
    fig_bar = style_chart(fig_bar, 320)
    fig_bar.update_layout(showlegend=False, yaxis_title="Number of Records", xaxis_title="")
    st.plotly_chart(fig_bar, width="stretch", config={"displayModeBar": False})
    st.markdown("---")
    actual_labels_available = st.session_state.get("actual_labels_available", False)
    if actual_labels_available:
        section_header("Model Performance", "Evaluate the intrusion detection model against actual labels.")
        if "actual_label" not in results.columns:
            st.warning("Actual label column is missing.")
        else:
            valid_mask = results["actual_label"].notna()
            actual = results.loc[valid_mask, "actual_label"]
            actual_numeric = pd.to_numeric(actual, errors="coerce")
            predicted_numeric = pd.to_numeric(results["predicted_label"], errors="coerce")
            evaluation_mask = (
                results["actual_label"].notna()
                & actual_numeric.isin([0, 1])
                & predicted_numeric.isin([0, 1])
            )
            actual = actual_numeric.loc[evaluation_mask].astype(int).to_numpy()
            predicted = predicted_numeric.loc[evaluation_mask].astype(int).to_numpy()
            if len(actual) > 0:
                accuracy = accuracy_score(actual, predicted)
                precision = precision_score(actual, predicted, zero_division=0)
                recall = recall_score(actual, predicted, zero_division=0)
                f1 = f1_score(actual, predicted, zero_division=0)
                st.caption(f"Evaluation based on {len(actual):,} valid labeled records.")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{accuracy * 100:.2f}%", help="Percentage of correctly classified records.")
                with col2:
                    st.metric("Precision", f"{precision * 100:.2f}%", help="Percentage of predicted attacks that were actual attacks.")
                with col3:
                    st.metric("Recall", f"{recall * 100:.2f}%", help="Percentage of actual attacks detected.")
                with col4:
                    st.metric("F1-Score", f"{f1 * 100:.2f}%", help="Harmonic mean of precision and recall.")
                st.markdown("#### Performance Metrics Comparison")
                metrics_df = pd.DataFrame({
                    "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
                    "Score": [accuracy, precision, recall, f1]
                })
                fig_metrics = px.bar(
                    metrics_df, x="Metric", y="Score",
                    text=metrics_df["Score"].apply(lambda x: f"{x * 100:.2f}%"),
                    color="Score",
                    color_continuous_scale=["#404040", "#606060", "#808080"]
                )
                fig_metrics.update_traces(textposition="outside", textfont=dict(color="#f8fafc"))
                fig_metrics.update_layout(yaxis_range=[0, 1.15], coloraxis_showscale=False, yaxis_title="Performance Score", xaxis_title="")
                fig_metrics = style_chart(fig_metrics, 350)
                st.plotly_chart(fig_metrics, width="stretch", config={"displayModeBar": False})
                st.markdown("---")
                section_header("Confusion Matrix", "Understand how accurately the model classifies each traffic category.")
                cm = confusion_matrix(actual, predicted, labels=[0, 1])
                cm_fig = go.Figure(
                    data=go.Heatmap(
                        z=cm,
                        x=["Predicted Benign", "Predicted Attack"],
                        y=["Actual Benign", "Actual Attack"],
                        colorscale=[[0, "#111111"], [0.5, "#404040"], [1, "#808080"]],
                        text=cm, texttemplate="%{text}", textfont=dict(size=22, color="white"),
                        showscale=True, hovertemplate=("%{y}<br>%{x}<br>Records: %{z:,}<extra></extra>")
                    )
                )
                cm_fig.update_layout(height=400, xaxis_title="Predicted Classification", yaxis_title="Actual Classification")
                cm_fig = style_chart(cm_fig, 400)
                st.plotly_chart(cm_fig, width="stretch", config={"displayModeBar": False})
                section_header("Classification Report", "Detailed precision, recall, and F1-score for each class.")
                report = classification_report(
                    actual, predicted, labels=[0, 1], target_names=["Benign", "Attack"],
                    zero_division=0, output_dict=True
                )
                report_df = pd.DataFrame(report).transpose()
                st.dataframe(report_df.style.format("{:.4f}", na_rep="-"), width="stretch")
            else:
                st.warning("No valid actual labels are available for model evaluation.")
    else:
        render_html("""
        <div class="info-banner">
            <b>Model evaluation is currently unavailable</b>
            <br><br>
            Actual ground-truth labels were not provided. Prediction analytics are available, but accuracy,
            precision, recall, and F1-score require actual labels.
        </div>
        """)
    st.markdown("---")
    section_header("Detailed Prediction Results", "Explore individual network traffic predictions and investigate suspicious activity.")
    filter_col1, filter_col2, filter_col3 = st.columns([1.2, 1.5, 1])
    with filter_col1:
        filter_option = st.selectbox("Prediction Category", ["All Records", "Normal Traffic Only", "Malicious Traffic Only"], key="analytics_prediction_filter")
    with filter_col2:
        search_term = st.text_input("Search Records", placeholder="Search values or column names...", key="analytics_search")
    with filter_col3:
        rows_to_display = st.selectbox("Rows to Display", [20, 50, 100, 250, 500], index=2, key="analytics_rows")
    filtered_results = results.copy()
    if filter_option == "Normal Traffic Only":
        filtered_results = filtered_results[filtered_results["predicted_label"] == 0]
    elif filter_option == "Malicious Traffic Only":
        filtered_results = filtered_results[filtered_results["predicted_label"] == 1]
    if search_term.strip():
        search_mask = filtered_results.astype(str).apply(
            lambda row: row.str.contains(search_term.strip(), case=False, na=False, regex=False)
        ).any(axis=1)
        filtered_results = filtered_results[search_mask]
    render_html(f"""
        <div class="info-banner">
            <b>Search Results</b><br>Showing <b>{len(filtered_results):,}</b> out of <b>{total_records:,}</b> records.
        </div>
    """)
    preferred_columns = ["prediction", "actual_class", "attack_probability", "confidence"]
    display_columns = [col for col in preferred_columns if col in filtered_results.columns]
    excluded_columns = ["predicted_label", "actual_label"]
    feature_columns = [col for col in filtered_results.columns if col not in display_columns and col not in excluded_columns]
    display_columns.extend(feature_columns[:5])
    display_columns = list(dict.fromkeys(display_columns))
    if not filtered_results.empty:
        display_df = filtered_results[display_columns].head(rows_to_display).copy()
        def highlight_prediction(row):
            prediction = row.get("prediction", "")
            if prediction == "Benign":
                return ["background-color: rgba(153, 153, 153, 0.12); color: #d0d0d0;"] * len(row)
            elif prediction == "Attack":
                return ["background-color: rgba(119, 119, 119, 0.12); color: #c0c0c0;"] * len(row)
            return [""] * len(row)
        if "prediction" in display_df.columns:
            styled_df = display_df.style.apply(highlight_prediction, axis=1)
            st.dataframe(styled_df, width="stretch", height=430)
        else:
            st.dataframe(display_df, width="stretch", height=430)
        if len(filtered_results) > rows_to_display:
            st.caption(f"Showing first {rows_to_display:,} records. Use the CSV download below to access all matching records.")
    else:
        st.warning("No records match your current filters or search.")
    st.markdown("---")
    section_header("Export Center", "Download prediction results for reporting, investigation, and further analysis.")
    col1, col2 = st.columns(2)
    with col1:
        render_html("""
        <div class="download-card">
            <div class="download-title">Complete Prediction Report</div>
            <div class="download-description">Export all analyzed network traffic records, prediction labels, probabilities, and confidence scores.</div>
        </div>
        """)
        st.download_button(label="Download Full Results CSV", data=dataframe_to_csv(results), file_name="prediction_results.csv", mime="text/csv", width="stretch", key="download_full_results")
    with col2:
        suspicious = results[results["predicted_label"] == 1].copy()
        render_html(f"""
        <div class="download-card">
            <div class="download-title">Suspicious Traffic Report</div>
            <div class="download-description">Export only malicious network traffic records for security investigation.<br><b>{len(suspicious):,} suspicious records found.</b></div>
        </div>
        """)
        if not suspicious.empty:
            st.download_button(label="Download Suspicious Records", data=dataframe_to_csv(suspicious), file_name="suspicious_records.csv", mime="text/csv", width="stretch", key="download_suspicious")
        else:
            st.info("No suspicious records are available.")
    st.markdown("---")
    section_header("Additional Statistics", "Confidence analysis and further insights into the prediction results.")
    col1, col2, col3 = st.columns(3)
    if "confidence" in results.columns:
        confidence = pd.to_numeric(results["confidence"], errors="coerce")
        valid_confidence = confidence.dropna()
        high_confidence = int((valid_confidence > 0.90).sum())
        low_confidence = int((valid_confidence < 0.50).sum())
        average_confidence = valid_confidence.mean() * 100 if not valid_confidence.empty else 0
        with col1:
            st.metric("High Confidence (>90%)", f"{high_confidence:,}")
        with col2:
            st.metric("Low Confidence (<50%)", f"{low_confidence:,}")
        with col3:
            st.metric("Average Confidence", f"{average_confidence:.2f}%")
    else:
        st.info("Confidence statistics are unavailable because the confidence column is missing.")
    if actual_labels_available and "actual_label" in results.columns:
        st.markdown("---")
        section_header("Prediction Error Analysis", "Identify incorrectly classified network traffic records.")
        valid_mask = results["actual_label"].notna()
        actual_numeric = pd.to_numeric(results["actual_label"], errors="coerce")
        predicted_numeric = pd.to_numeric(results["predicted_label"], errors="coerce")
        valid_mask = valid_mask & actual_numeric.isin([0, 1]) & predicted_numeric.isin([0, 1])
        errors = results[valid_mask & (actual_numeric != predicted_numeric)].copy()
        correct_count = int(valid_mask.sum() - len(errors))
        error_count = len(errors)
        total_valid = int(valid_mask.sum())
        error_rate = error_count / total_valid * 100 if total_valid > 0 else 0
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Correct Predictions", f"{correct_count:,}")
        with col2:
            st.metric("Misclassified Records", f"{error_count:,}")
        with col3:
            st.metric("Error Rate", f"{error_rate:.2f}%")
        if error_count > 0:
            st.warning(f"Found {error_count:,} incorrectly classified network traffic records.")
            error_columns = [col for col in ["prediction", "actual_class", "actual_label", "predicted_label", "attack_probability", "confidence"] if col in errors.columns]
            error_columns.extend([col for col in feature_columns[:3] if col in errors.columns and col not in error_columns])
            st.dataframe(errors[error_columns].head(50), width="stretch", height=350)
            st.download_button(label="Download Misclassified Records", data=dataframe_to_csv(errors), file_name="misclassified_records.csv", mime="text/csv", width="stretch", key="download_errors")
        elif total_valid > 0:
            st.success("No prediction errors found in the valid labeled records!")
        else:
            st.info("No valid labeled records are available for error analysis.")
    st.markdown("---")
    render_html("""
    <div style="text-align: center; padding: 18px; color: #606060; font-size: 0.82rem;">
        <b>Network Intrusion Detection System</b><br><br>Security Analytics Dashboard<br>Monitor • Detect • Analyze • Protect
    </div>
    """)
