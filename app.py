"""
app.py
------
Streamlit demo app for the Telco Customer Churn classification models.

Features:
  a. CSV upload for test data
  b. Model selection dropdown
  c. Display of evaluation metrics
  d. Confusion matrix / classification report

Run locally with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, classification_report
)

st.set_page_config(page_title="Telco Churn Classifier Demo", layout="wide")


# Load saved artifacts (trained once by train_models.py)
MODEL_NAMES = ["Logistic Regression", "Decision Tree", "kNN", "Naive Bayes", "Random Forest"]

@st.cache_resource
def load_artifacts():
    models = {name: joblib.load(f"model/{name.replace(' ', '_')}.pkl") for name in MODEL_NAMES}
    scaler = joblib.load("model/scaler.pkl")
    encoder_columns = joblib.load("model/encoder_columns.pkl")
    label_encoder = joblib.load("model/label_encoder.pkl")
    categorical_columns = joblib.load("model/categorical_columns.pkl")
    return models, scaler, encoder_columns, label_encoder, categorical_columns

models, scaler, encoder_columns, label_encoder, categorical_columns = load_artifacts()

MODELS_NEEDING_SCALED_INPUT = {"Logistic Regression", "kNN"}


# Preprocessing helper: Mirrors the train_models.py, so the app and training script never drift apart
def preprocess(df: pd.DataFrame):
    data = df.copy()

    if "customerID" in data.columns:
        data = data.drop(columns=["customerID"])

    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0)

    y_true = None
    if "Churn" in data.columns:
        y_true = label_encoder.transform(data["Churn"])
        data = data.drop(columns=["Churn"])

    encoded = pd.get_dummies(data, columns=[c for c in categorical_columns if c in data.columns], drop_first=True)
    encoded = encoded.reindex(columns=encoder_columns, fill_value=0)

    return encoded, y_true


# UI
st.title("Telco Customer Churn — Classification Model Demo")
st.write(
    "Upload test data (CSV) in the original Telco Customer Churn schema, "
    "pick a model, and see how it performs."
)

uploaded_file = st.file_uploader("Upload test_data.csv", type="csv")

model_name = st.selectbox("Choose a model", MODEL_NAMES)

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)
    st.subheader("Preview of uploaded data")
    st.dataframe(raw_df.head())

    try:
        X, y_true = preprocess(raw_df)
    except Exception as e:
        st.error(f"Could not process this file — make sure it matches the Telco Churn schema. Details: {e}")
        st.stop()

    if y_true is None:
        st.warning(
            "No 'Churn' column found in the uploaded file, so predictions will be "
            "shown but evaluation metrics can't be calculated. Upload a file that "
            "includes the true 'Churn' label to see metrics."
        )

    model = models[model_name]
    X_input = scaler.transform(X) if model_name in MODELS_NEEDING_SCALED_INPUT else X

    preds = model.predict(X_input)
    probs = model.predict_proba(X_input)[:, 1]

    pred_labels = label_encoder.inverse_transform(preds)

    st.subheader("Predictions")
    result_df = raw_df.copy()
    result_df["Predicted_Churn"] = pred_labels
    result_df["Churn_Probability"] = probs.round(4)
    st.dataframe(result_df.head(20))

    if y_true is not None:
        st.subheader(f"Evaluation Metrics — {model_name}")

        acc = accuracy_score(y_true, preds)
        auc = roc_auc_score(y_true, probs)
        prec = precision_score(y_true, preds)
        rec = recall_score(y_true, preds)
        f1 = f1_score(y_true, preds)
        mcc = matthews_corrcoef(y_true, preds)

        col1, col2, col3, col4, col5, col6 = st.columns(6)
        col1.metric("Accuracy", f"{acc:.3f}")
        col2.metric("AUC", f"{auc:.3f}")
        col3.metric("Precision", f"{prec:.3f}")
        col4.metric("Recall", f"{rec:.3f}")
        col5.metric("F1 Score", f"{f1:.3f}")
        col6.metric("MCC", f"{mcc:.3f}")

        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_true, preds)
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_,
            ax=ax
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

        st.subheader("Classification Report")
        report = classification_report(
            y_true, preds, target_names=label_encoder.classes_, output_dict=True
        )
        st.dataframe(pd.DataFrame(report).transpose().round(3))
else:
    st.info("Upload a CSV file to get started. You can use the provided test_data.csv.")
