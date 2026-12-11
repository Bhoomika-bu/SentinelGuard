import streamlit as st
import joblib
import pandas as pd
import json
import os

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------
st.set_page_config(
    page_title="SentinelGuard",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ SentinelGuard")
st.subheader("Credit Card Fraud Detection System")
st.write("Machine Learning Based Fraud Detection Dashboard")

st.divider()

# -----------------------------------------
# LOAD MODELS AND METRICS
# -----------------------------------------
@st.cache_resource
def load_models():
    rf_model = joblib.load("random_forest_model.pkl")
    lr_model = joblib.load("logistic_regression_model.pkl")
    scaler = joblib.load("scaler.pkl")

    with open("model_metrics.json", "r") as f:
        metrics = json.load(f)

    return rf_model, lr_model, scaler, metrics


try:
    rf_model, lr_model, scaler, metrics = load_models()

except Exception as e:
    st.error(f"Loading Error: {e}")
    st.info(
        "Check whether all three model files and "
        "model_metrics.json are inside the project folder."
    )
    st.stop()

# -----------------------------------------
# GET ACTUAL MODEL METRICS
# -----------------------------------------
rf = metrics["Random Forest"]
lr = metrics["Logistic Regression"]

# -----------------------------------------
# MODEL OVERVIEW
# -----------------------------------------
st.header("📊 Model Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("RF Accuracy", f"{rf['accuracy']:.2%}")
col2.metric("LR Accuracy", f"{lr['accuracy']:.2%}")
col3.metric("RF ROC-AUC", f"{rf['roc_auc']:.4f}")
col4.metric("LR ROC-AUC", f"{lr['roc_auc']:.4f}")

st.divider()

# -----------------------------------------
# MODEL COMPARISON
# -----------------------------------------
st.header("📈 Model Comparison")

comparison_data = pd.DataFrame({
    "Model": ["Random Forest", "Logistic Regression"],
    "Accuracy": [rf["accuracy"] * 100, lr["accuracy"] * 100],
    "Precision": [rf["precision"] * 100, lr["precision"] * 100],
    "Recall": [rf["recall"] * 100, lr["recall"] * 100],
    "F1 Score": [rf["f1_score"] * 100, lr["f1_score"] * 100],
    "ROC-AUC": [rf["roc_auc"], lr["roc_auc"]]
})

st.bar_chart(comparison_data.set_index("Model"))
st.dataframe(
    comparison_data.round(4),
    use_container_width=True,
    hide_index=True
)

st.divider()

# -----------------------------------------
# CONFUSION MATRICES
# -----------------------------------------
st.header("🔍 Model Evaluation")

col1, col2 = st.columns(2)

with col1:
    st.subheader("🌲 Random Forest")

    rf_cm = pd.DataFrame(
        [[rf["tn"], rf["fp"]], [rf["fn"], rf["tp"]]],
        index=["Actual Genuine", "Actual Fraud"],
        columns=["Predicted Genuine", "Predicted Fraud"]
    )

    st.dataframe(rf_cm, use_container_width=True)

    st.metric("Precision", f"{rf['precision']:.2%}")
    st.metric("Recall", f"{rf['recall']:.2%}")
    st.metric("F1 Score", f"{rf['f1_score']:.2%}")

with col2:
    st.subheader("📉 Logistic Regression")

    lr_cm = pd.DataFrame(
        [[lr["tn"], lr["fp"]], [lr["fn"], lr["tp"]]],
        index=["Actual Genuine", "Actual Fraud"],
        columns=["Predicted Genuine", "Predicted Fraud"]
    )

    st.dataframe(lr_cm, use_container_width=True)

    st.metric("Precision", f"{lr['precision']:.2%}")
    st.metric("Recall", f"{lr['recall']:.2%}")
    st.metric("F1 Score", f"{lr['f1_score']:.2%}")

st.divider()

# -----------------------------------------
# TRANSACTION FRAUD DETECTION
# -----------------------------------------
st.header("💳 Transaction Fraud Detection")

st.write(
    "Upload a CSV containing complete transaction features "
    "to detect genuine and fraudulent transactions."
)

model_choice = st.selectbox(
    "Select Machine Learning Model",
    ["Random Forest", "Logistic Regression"]
)

uploaded_file = st.file_uploader(
    "Upload Transaction CSV File",
    type=["csv"]
)

# Required dataset columns
feature_columns = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)

if uploaded_file is not None:

    try:
        input_data = pd.read_csv(uploaded_file)

        # Remove actual label if present
        if "Class" in input_data.columns:
            input_data = input_data.drop(columns=["Class"])

        missing_columns = [
            col for col in feature_columns
            if col not in input_data.columns
        ]

        if missing_columns:
            st.error(
                "Missing required columns: "
                + ", ".join(missing_columns)
            )

        else:
            # Keep correct feature order
            input_data = input_data[feature_columns]

            st.success("Transaction data uploaded successfully!")

            st.write("Uploaded Transaction Preview")
            st.dataframe(input_data.head(), use_container_width=True)

            if st.button(
                "🔍 Detect Fraud",
                use_container_width=True
            ):

                if model_choice == "Random Forest":
                    predictions = rf_model.predict(input_data)

                    if hasattr(rf_model, "predict_proba"):
                        probabilities = rf_model.predict_proba(input_data)[:, 1]
                    else:
                        probabilities = None

                else:
                    scaled_input = scaler.transform(input_data)
                    predictions = lr_model.predict(scaled_input)
                    probabilities = lr_model.predict_proba(scaled_input)[:, 1]

                results = input_data.copy()

                results["Prediction"] = [
                    "Fraud" if p == 1 else "Genuine"
                    for p in predictions
                ]

                if probabilities is not None:
                    results["Fraud Probability (%)"] = (
                        probabilities * 100
                    ).round(2)

                st.subheader("Prediction Results")
                st.dataframe(results, use_container_width=True)

                fraud_count = int((predictions == 1).sum())
                genuine_count = int((predictions == 0).sum())

                col1, col2 = st.columns(2)
                col1.metric("Fraud Transactions", fraud_count)
                col2.metric("Genuine Transactions", genuine_count)

                if fraud_count > 0:
                    st.error(
                        f"🚨 {fraud_count} suspicious transaction(s) detected!"
                    )
                else:
                    st.success("✅ No fraudulent transactions detected.")

                csv_data = results.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Prediction Results",
                    data=csv_data,
                    file_name="sentinelguard_predictions.csv",
                    mime="text/csv"
                )

    except Exception as e:
        st.error(f"Prediction Error: {e}")

else:
    st.info(
        "Please upload a CSV with Time, V1-V28 and Amount columns. "
        "Complete transaction features are required for prediction."
    )

st.divider()

# -----------------------------------------
# FOOTER
# -----------------------------------------
st.info(
    "SentinelGuard | AI-Based Credit Card Fraud Detection | "
    "Machine Learning Project"
)