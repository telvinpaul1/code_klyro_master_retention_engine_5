# ============================================================
# KLYRO MASTER RETENTION ENGINE
# Learner Dropout Risk Prediction Dashboard
# CatBoost Machine Learning Model
# ============================================================

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ------------------------------------------------------------
# 1. PAGE CONFIGURATION
# ------------------------------------------------------------
st.set_page_config(
    page_title="Klyro Retention AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------
# 2. CUSTOM DASHBOARD STYLING
# ------------------------------------------------------------
def apply_custom_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
        .stApp {
            background: radial-gradient(circle at 10% 0%, rgba(35,193,170,.10), transparent 28%),
                        radial-gradient(circle at 95% 5%, rgba(91,108,240,.12), transparent 30%),
                        #f5f7fb;
        }
        [data-testid="stHeader"] { background: rgba(245,247,251,.88); }
        [data-testid="stSidebar"] { background: linear-gradient(180deg,#111c3a 0%,#172b50 100%); }
        [data-testid="stSidebar"] * { color: #eef4ff; }
        [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.18); }

        .hero {
            background: linear-gradient(115deg,#14284f 0%,#244c79 55%,#167d83 100%);
            padding: 30px 34px; border-radius: 22px; color: white;
            box-shadow: 0 14px 35px rgba(24,53,91,.18); margin-bottom: 22px;
        }
        .hero-kicker {
            color: #9ce8dd; font-size: .78rem; font-weight: 800;
            letter-spacing: 2px; text-transform: uppercase; margin-bottom: 8px;
        }
        .hero h1 { color: white; font-size: 2.25rem; font-weight: 800; margin: 0 0 8px 0; line-height: 1.15; }
        .hero p { color: #e0eafa; font-size: 1.02rem; margin: 0; max-width: 780px; }
        .section-heading { color: #172b50; font-size: 1.22rem; font-weight: 800; margin: 12px 0 4px 0; }
        .section-subtitle { color: #65738b; font-size: .91rem; margin-bottom: 14px; }

        .metric-card {
            background: white; border: 1px solid #e4eaf3; border-radius: 17px;
            padding: 17px 20px; box-shadow: 0 6px 20px rgba(31,54,88,.06); min-height: 112px;
        }
        .metric-label { color: #687891; font-size: .83rem; font-weight: 700; margin-bottom: 7px; }
        .metric-value { color: #172b50; font-size: 1.8rem; font-weight: 800; line-height: 1.1; }

        .risk-panel { border-radius: 20px; padding: 22px 24px; margin: 12px 0 18px 0; border: 1px solid transparent; }
        .risk-high { background: linear-gradient(120deg,#fff0f0,#fff8f5); border-color: #ffd4cf; }
        .risk-low { background: linear-gradient(120deg,#eafaf4,#f4fcf8); border-color: #c8efdf; }
        .risk-title { font-size: 1.22rem; font-weight: 800; margin-bottom: 5px; }
        .risk-high .risk-title { color: #b42318; }
        .risk-low .risk-title { color: #087443; }
        .risk-copy { color: #53627a; font-size: .94rem; }

        div.stButton > button[kind="primary"] {
            background: linear-gradient(100deg,#167d83,#4266d5); color: white; border: 0;
            border-radius: 12px; padding: .72rem 1.2rem; font-weight: 800;
            box-shadow: 0 7px 18px rgba(44,111,153,.20);
        }
        div.stButton > button[kind="primary"]:hover {
            background: linear-gradient(100deg,#126b72,#3456c2); border: 0; color: white;
        }
        div[data-testid="stDownloadButton"] button { border-radius: 11px; font-weight: 700; }
        .footer { color: #7b8799; font-size: .8rem; text-align: center; padding: 18px 0 8px 0; }
        .pill {
            display: inline-block; padding: 5px 11px; border-radius: 30px;
            background: rgba(156,232,221,.16); border: 1px solid rgba(156,232,221,.36);
            color: #c4fff4; font-size: .76rem; font-weight: 700; margin-top: 13px;
        }
        div[data-testid="stExpander"] { background: white; border: 1px solid #e4eaf3; border-radius: 14px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


apply_custom_styles()


# ------------------------------------------------------------
# 3. LOAD THE TRAINED CATBOOST PIPELINE
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = (
    BASE_DIR / "models" / "models" / "saved_models"
    / "catboost_dropout_model.joblib"
)


@st.cache_resource
def load_model(model_path):
    """Load the complete preprocessing and CatBoost pipeline."""
    return joblib.load(model_path)


if not MODEL_PATH.exists():
    st.error(f"CatBoost model not found: {MODEL_PATH}")
    st.info(
        "Check that the model is committed at "
        "`models/models/saved_models/catboost_dropout_model.joblib`."
    )
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as error:
    st.error(f"The CatBoost model could not be loaded: {error}")
    st.stop()


# ------------------------------------------------------------
# 4. MODEL INPUT FEATURES
# ------------------------------------------------------------
MODEL_FEATURES = [
    "pathway_id",
    "early_total_activities",
    "early_active_days",
    "early_first_activity_day",
    "early_last_activity_day",
    "early_average_days_since_enrollment",
    "early_total_duration_minutes",
    "early_missing_duration_records",
]


# ------------------------------------------------------------
# 5. SIDEBAR
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎓 KLYRO")
    st.markdown("### Retention Intelligence")
    st.caption("LEARNER SUCCESS • EARLY INTERVENTION")
    st.divider()
    st.markdown("**Model information**")
    st.markdown(
        """
        - **Algorithm:** CatBoost
        - **Task:** Binary classification
        - **Target:** `dropout_flag`
        - **Feature window:** 30-day early-warning features
        - **Input features:** 8
        """
    )
    st.divider()
    st.markdown("**How to use the dashboard**")
    st.markdown(
        """
        1. Enter the learner's pathway ID.
        2. Add early activity details.
        3. Set the risk threshold.
        4. Select **Assess learner risk**.
        5. Review and download the result.
        """
    )
    st.divider()
    st.caption("Klyro Retention AI · Machine learning decision support")


# ------------------------------------------------------------
# 6. DASHBOARD HEADER AND SUMMARY
# ------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Learner success analytics</div>
        <h1>Klyro Master Retention Engine</h1>
        <p>Identify potential learner dropout risk from early engagement patterns
        and support timely, evidence-informed intervention.</p>
        <span class="pill">● CATBOOST MODEL · 30-DAY FEATURE SET</span>
    </div>
    """,
    unsafe_allow_html=True,
)

top1, top2, top3 = st.columns(3)
for column, label, value in [
    (top1, "PREDICTION ENGINE", "CatBoost"),
    (top2, "MODEL INPUTS", "8 features"),
    (top3, "ANALYSIS WINDOW", "30 days"),
]:
    with column:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")


# ------------------------------------------------------------
# 7. LEARNER INPUT FORM
# ------------------------------------------------------------
st.markdown('<div class="section-heading">Learner risk assessment</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">Enter values using the same definitions and units used when training the model.</div>',
    unsafe_allow_html=True,
)

with st.form("learner_assessment_form"):
    profile_col, engagement_col = st.columns(2, gap="large")

    with profile_col:
        st.markdown("### 👤 Learner profile")
        pathway_id = st.text_input(
            "Pathway ID", value="", placeholder="Enter learner pathway ID",
            help="Use the pathway identifier format represented in the training data.",
        )
        early_total_activities = st.number_input("Total early activities", min_value=0, value=5, step=1)
        early_active_days = st.number_input("Early active days", min_value=0, value=3, step=1)
        early_first_activity_day = st.number_input("First activity day", min_value=0.0, value=1.0, step=1.0)

    with engagement_col:
        st.markdown("### 📈 Engagement information")
        early_last_activity_day = st.number_input("Last activity day", min_value=0.0, value=7.0, step=1.0)
        early_average_days_since_enrollment = st.number_input(
            "Average days since enrolment", min_value=0.0, value=15.0, step=1.0
        )
        early_total_duration_minutes = st.number_input(
            "Total activity duration (minutes)", min_value=0.0, value=120.0, step=10.0
        )
        early_missing_duration_records = st.number_input("Missing duration records", min_value=0, value=0, step=1)

    st.markdown("### ⚙️ Prediction settings")
    threshold = st.slider(
        "Dropout risk classification threshold",
        min_value=0.10, max_value=0.90, value=0.50, step=0.05,
        help="Lower thresholds flag more learners; higher thresholds flag fewer.",
    )
    submitted = st.form_submit_button("🔍 Assess learner risk", type="primary", use_container_width=True)


# ------------------------------------------------------------
# 8. PREDICTION AND RESULTS
# ------------------------------------------------------------
if submitted:
    if not pathway_id.strip():
        st.warning("Please enter a valid Pathway ID.")
    elif early_active_days > early_last_activity_day and early_last_activity_day > 0:
        st.warning("Please check the activity information. Active days cannot exceed the recorded last activity day.")
    elif early_first_activity_day > early_last_activity_day:
        st.warning("First activity day cannot be greater than last activity day.")
    else:
        learner_data = {
            "pathway_id": pathway_id.strip(),
            "early_total_activities": early_total_activities,
            "early_active_days": early_active_days,
            "early_first_activity_day": early_first_activity_day,
            "early_last_activity_day": early_last_activity_day,
            "early_average_days_since_enrollment": early_average_days_since_enrollment,
            "early_total_duration_minutes": early_total_duration_minutes,
            "early_missing_duration_records": early_missing_duration_records,
        }
        learner_df = pd.DataFrame([learner_data], columns=MODEL_FEATURES)

        try:
            probabilities = model.predict_proba(learner_df)[0]
            positive_class_index = list(model.classes_).index(1)
            dropout_probability = float(probabilities[positive_class_index])
            dropout_percentage = dropout_probability * 100
            prediction = int(dropout_probability >= threshold)

            st.divider()
            st.markdown('<div class="section-heading">Assessment results</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-subtitle">Generated by the saved CatBoost prediction pipeline.</div>',
                unsafe_allow_html=True,
            )

            result_cols = st.columns(3)
            result_cards = [
                ("ESTIMATED DROPOUT PROBABILITY", f"{dropout_percentage:.1f}%"),
                ("SELECTED THRESHOLD", f"{threshold * 100:.0f}%"),
                ("LEARNER PATHWAY", pathway_id.strip()),
            ]
            for column, (label, value) in zip(result_cols, result_cards):
                with column:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-label">{label}</div>'
                        f'<div class="metric-value" style="font-size:1.45rem;">{value}</div></div>',
                        unsafe_allow_html=True,
                    )

            st.write("")
            st.progress(min(max(dropout_probability, 0.0), 1.0))

            if prediction == 1:
                st.markdown(
                    f"""
                    <div class="risk-panel risk-high">
                        <div class="risk-title">⚠ Higher dropout risk identified</div>
                        <div class="risk-copy">The estimated dropout probability ({dropout_percentage:.1f}%)
                        meets or exceeds the selected threshold ({threshold * 100:.0f}%).
                        Review the learner's engagement and consider appropriate support or intervention.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="risk-panel risk-low">
                        <div class="risk-title">✓ Lower dropout risk identified</div>
                        <div class="risk-copy">The estimated dropout probability ({dropout_percentage:.1f}%)
                        is below the selected threshold ({threshold * 100:.0f}%).
                        Continue monitoring learner engagement.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with st.expander("View learner input details"):
                st.dataframe(learner_df, use_container_width=True, hide_index=True)

            prediction_result = learner_df.copy()
            prediction_result["dropout_probability"] = dropout_probability
            prediction_result["dropout_risk_percentage"] = dropout_percentage
            prediction_result["predicted_dropout_flag"] = prediction
            prediction_result["classification_threshold"] = threshold
            csv_data = prediction_result.to_csv(index=False).encode("utf-8")

            st.download_button(
                "⬇ Download prediction result (CSV)",
                data=csv_data,
                file_name="klyro_learner_risk_prediction.csv",
                mime="text/csv",
                use_container_width=True,
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# ------------------------------------------------------------
# 9. FOOTER AND MODEL LIMITATIONS
# ------------------------------------------------------------
st.divider()
st.markdown(
    """
    <div class="footer">
        <strong>Klyro Retention AI</strong> · CatBoost learner dropout-risk model<br>
        Decision-support tool only. A risk score is not a definitive determination
        that a learner will drop out. Review predictions alongside learner
        circumstances and other relevant evidence.
    </div>
    """,
    unsafe_allow_html=True,
)
