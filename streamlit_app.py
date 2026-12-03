
# ============================================================
# KLYRO MASTER RETENTION ENGINE
# Learner Dropout Risk Prediction Dashboard
# CatBoost Machine Learning Model
# ============================================================

# Import required libraries
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path


def main():
    # ============================================================
    # 1. APPLICATION CONFIGURATION
    # ============================================================

    st.set_page_config(
        page_title="Klyro | Learner Retention Engine",
        page_icon="🎓",
        layout="wide"
    )


    # ============================================================
    # 2. LOAD SAVED CATBOOST MODEL
    # ============================================================

    # Identify the main project directory
    BASE_DIR = Path(__file__).resolve().parent

    # Locate the saved CatBoost model
    MODEL_PATH = (
        BASE_DIR
        / "models"
        / "models"
        / "saved_models"
        / "catboost_dropout_model.joblib"
    )

    # Stop execution if the model file cannot be found
    if not MODEL_PATH.exists():
        st.error(f"CatBoost model not found: {MODEL_PATH}")
        st.stop()

    # Load the complete trained CatBoost pipeline
    @st.cache_resource
    def load_model(model_path):
        return joblib.load(model_path)

    model = load_model(MODEL_PATH)


    # ============================================================
    # 3. DEFINE MODEL FEATURES
    # ============================================================

    # These are the eight baseline features used during training
    MODEL_FEATURES = [
        "pathway_id",
        "early_total_activities",
        "early_active_days",
        "early_first_activity_day",
        "early_last_activity_day",
        "early_average_days_since_enrollment",
        "early_total_duration_minutes",
        "early_missing_duration_records"
    ]


    # ============================================================
    # 4. APPLICATION HEADER
    # ============================================================

    st.title("🎓 Klyro Master Retention Engine")

    st.subheader("AI-Powered Learner Dropout Risk Prediction")

    st.write(
        """
        Klyro uses machine learning to analyse early learner activity
        and identify learners who may be at risk of dropping out.

        The CatBoost model generates a dropout-risk probability
        to support proactive learner engagement and intervention.
        """
    )

    st.divider()


    # ============================================================
    # 5. SIDEBAR - PROJECT INFORMATION
    # ============================================================

    st.sidebar.title("About Klyro")

    st.sidebar.write(
        """
        **Model:** CatBoost

        **Task:** Supervised Classification

        **Prediction Target:** dropout_flag

        **Feature Set:** 30-day early-warning features

        **Input Features:** 8

        **Purpose:** Learner retention and early intervention.
        """
    )

    st.sidebar.divider()

    st.sidebar.caption(
        "Klyro Master Retention Engine | Machine Learning Deployment"
    )


    # ============================================================
    # 6. LEARNER INFORMATION
    # ============================================================

    st.header("Learner Activity Information")

    st.write(
        "Enter the learner's activity information using the "
        "same definitions and units used during model training."
    )

    # Create two columns for the input fields
    col1, col2 = st.columns(2)


    # ============================================================
    # 7. COLLECT LEARNER INPUTS
    # ============================================================

    with col1:

        st.subheader("Learner Profile")

        # Categorical learner pathway
        pathway_id = st.text_input(
            "Pathway ID",
            value="",
            placeholder="Enter learner pathway ID"
        )

        # Total number of learner activities
        early_total_activities = st.number_input(
            "Total Early Activities",
            min_value=0,
            value=5,
            step=1
        )

        # Number of days the learner was active
        early_active_days = st.number_input(
            "Early Active Days",
            min_value=0,
            value=3,
            step=1
        )

        # First activity day relative to enrollment
        early_first_activity_day = st.number_input(
            "First Activity Day",
            min_value=0.0,
            value=1.0,
            step=1.0
        )

    with col2:

        st.subheader("Engagement Information")

        # Last activity day relative to enrollment
        early_last_activity_day = st.number_input(
            "Last Activity Day",
            min_value=0.0,
            value=7.0,
            step=1.0
        )

        # Average days since enrollment
        early_average_days_since_enrollment = st.number_input(
            "Average Days Since Enrollment",
            min_value=0.0,
            value=15.0,
            step=1.0
        )

        # Total duration of learner activities
        early_total_duration_minutes = st.number_input(
            "Total Activity Duration (Minutes)",
            min_value=0.0,
            value=120.0,
            step=10.0
        )

        # Number of activity records without duration information
        early_missing_duration_records = st.number_input(
            "Missing Duration Records",
            min_value=0,
            value=0,
            step=1
        )


    # ============================================================
    # 8. PREDICTION SETTINGS
    # ============================================================

    st.divider()

    st.subheader("Prediction Settings")

    # Use the original classification threshold for the
    # initial model evaluation and deployment baseline.
    threshold = st.slider(
        "Dropout Risk Classification Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help=(
            "Adjust the probability threshold used to classify "
            "a learner as being at risk of dropout."
        )
    )


    # ============================================================
    # 9. PREDICT DROPOUT RISK
    # ============================================================

    if st.button("Predict Learner Dropout Risk", type="primary"):

        # Validate pathway ID
        if not pathway_id.strip():

            st.warning("Please enter a valid Pathway ID.")

        # Validate learner activity information
        elif early_active_days > early_last_activity_day and early_last_activity_day > 0:

            st.warning(
                "Please check the activity information. "
                "Active days cannot exceed the recorded last activity day."
            )

        elif early_first_activity_day > early_last_activity_day:

            st.warning(
                "First activity day cannot be greater than last activity day."
            )

        else:

            # ----------------------------------------------------
            # 9A. CREATE INPUT DATAFRAME
            # ----------------------------------------------------

            learner_data = {

                "pathway_id": pathway_id.strip(),

                "early_total_activities":
                    early_total_activities,

                "early_active_days":
                    early_active_days,

                "early_first_activity_day":
                    early_first_activity_day,

                "early_last_activity_day":
                    early_last_activity_day,

                "early_average_days_since_enrollment":
                    early_average_days_since_enrollment,

                "early_total_duration_minutes":
                    early_total_duration_minutes,

                "early_missing_duration_records":
                    early_missing_duration_records
            }

            # Convert learner information into a DataFrame
            learner_df = pd.DataFrame(
                [learner_data],
                columns=MODEL_FEATURES
            )

            # ----------------------------------------------------
            # 9B. GENERATE MODEL PREDICTION
            # ----------------------------------------------------

            try:

                # Predict dropout probability using the full pipeline
                probabilities = model.predict_proba(learner_df)[0]

                # Identify the position of the positive class (1)
                positive_class_index = list(model.classes_).index(1)

                # Extract dropout probability
                dropout_probability = probabilities[
                    positive_class_index
                ]

                # Convert probability into percentage
                dropout_percentage = dropout_probability * 100

                # Generate the predicted class using the selected threshold
                prediction = int(
                    dropout_probability >= threshold
                )

                # ------------------------------------------------
                # 9C. DISPLAY RESULTS
                # ------------------------------------------------

                st.divider()

                st.header("Learner Risk Assessment")

                result_col1, result_col2 = st.columns(2)

                with result_col1:

                    st.metric(
                        "Dropout Risk Probability",
                        f"{dropout_percentage:.2f}%"
                    )

                with result_col2:

                    st.metric(
                        "Classification Threshold",
                        f"{threshold * 100:.0f}%"
                    )

                # ------------------------------------------------
                # 9D. RISK CLASSIFICATION
                # ------------------------------------------------

                if prediction == 1:

                    st.error(
                        "HIGHER DROPOUT RISK IDENTIFIED"
                    )

                    st.write(
                        """
                        The model estimates that this learner has
                        a dropout probability at or above the
                        selected classification threshold.

                        **Recommended action:** Review the learner's
                        engagement and consider appropriate support
                        or intervention.
                        """
                    )

                else:

                    st.success(
                        "LOWER DROPOUT RISK IDENTIFIED"
                    )

                    st.write(
                        """
                        The model estimates that this learner's
                        dropout probability is below the selected
                        classification threshold.

                        Continue monitoring learner engagement.
                        """
                    )

                # ------------------------------------------------
                # 9E. DISPLAY INPUT SUMMARY
                # ------------------------------------------------

                with st.expander("View Learner Input Details"):

                    st.dataframe(
                        learner_df,
                        use_container_width=True
                    )

                # ------------------------------------------------
                # 9F. DOWNLOAD PREDICTION RESULT
                # ------------------------------------------------

                prediction_result = learner_df.copy()

                prediction_result["dropout_probability"] = (
                    dropout_probability
                )

                prediction_result["dropout_risk_percentage"] = (
                    dropout_percentage
                )

                prediction_result["predicted_dropout_flag"] = (
                    prediction
                )

                prediction_result["classification_threshold"] = (
                    threshold
                )

                csv_data = prediction_result.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Prediction Result",
                    data=csv_data,
                    file_name="klyro_learner_risk_prediction.csv",
                    mime="text/csv"
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )


    # ============================================================
    # 10. FOOTER
    # ============================================================

    st.divider()

    st.caption(
        """
        Klyro Master Retention Engine | CatBoost Dropout Risk Model

        This tool provides decision-support predictions, not
        definitive determinations of learner dropout. Predictions
        should be reviewed alongside learner circumstances and
        other relevant evidence.
        """
    )


# ---------------------------------------
# Run application
# ---------------------------------------

if __name__ == "__main__":
    main()
