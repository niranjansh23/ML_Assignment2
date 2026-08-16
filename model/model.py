"""
train_models.py
----------------
Trains Logistic Regression, Decision Tree, kNN, Gaussian Naive Bayes, and Random Forest classifiers on the Telco Customer Churn dataset to predict `Churn` (Yes/No)
 
Saves:
  - model/<model_name>.pkl        -> trained model
  - model/scaler.pkl              -> fitted StandardScaler (needed for LR/kNN at inference)
  - model/encoder_columns.pkl     -> column list after one-hot encoding (needed to align new data)
  - model/label_encoder.pkl       -> LabelEncoder for the target (Churn)
  - test_data.csv                 -> held-out test split, raw (pre-encoding) features + target
  - metrics_comparison.csv        -> the comparison table for the README
"""
 
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)
 
RANDOM_STATE = 42
 

# 1. Load data
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
 
TARGET = "Churn"
 
# customerID is a unique identifier, not a predictive feature -> drop
df = df.drop(columns=["customerID"])
 
# TotalCharges is stored as text and has 11 blank values for brand new customers (tenure = 0). Convert to numeric; blanks -> 0 (they haven't been billed yet, so 0 is the correct value, not missing data).
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
 

# 2. Train/test split BEFORE encoding, so we can save a clean raw test_data.csv that a grader (or the Streamlit app) can re-upload
train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=RANDOM_STATE, stratify=df[TARGET]
)
 
test_df.to_csv("test_data.csv", index=False)
print(f"Saved test_data.csv with {len(test_df)} rows")
 

# 3. Encode categorical features with one-hot, target with LabelEncoder
CAT_COLS = df.drop(columns=[TARGET]).select_dtypes(include="object").columns.tolist()
 
def encode_features(frame, encoder_columns=None):
    encoded = pd.get_dummies(frame, columns=CAT_COLS, drop_first=True)
    if encoder_columns is not None:
        encoded = encoded.reindex(columns=encoder_columns, fill_value=0)
    return encoded
 
X_train_raw = train_df.drop(columns=[TARGET])
X_test_raw = test_df.drop(columns=[TARGET])
 
X_train = encode_features(X_train_raw)
encoder_columns = X_train.columns.tolist()
X_test = encode_features(X_test_raw, encoder_columns=encoder_columns)
 
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(train_df[TARGET])  # No=0, Yes=1
y_test = label_encoder.transform(test_df[TARGET])
 
joblib.dump(encoder_columns, "model/encoder_columns.pkl")
joblib.dump(label_encoder, "model/label_encoder.pkl")
joblib.dump(CAT_COLS, "model/categorical_columns.pkl")
 

# 4. Scale numeric features (needed for Logistic Regression and kNN; harmless for tree-based models, so we scale once and reuse)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, "model/scaler.pkl")
 

# 5. Define models. Tree-based / NB models use the unscaled features; LR and kNN use scaled features
models = {
    "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), True),
    "Decision Tree": (DecisionTreeClassifier(random_state=RANDOM_STATE), False),
    "kNN": (KNeighborsClassifier(n_neighbors=11), True),
    "Naive Bayes": (GaussianNB(), False),
    "Random Forest": (RandomForestClassifier(n_estimators=100, max_depth=10, random_state=RANDOM_STATE), False),
}
 
results = []
 
for name, (model, needs_scaling) in models.items():
    Xtr = X_train_scaled if needs_scaling else X_train
    Xte = X_test_scaled if needs_scaling else X_test
 
    model.fit(Xtr, y_train)
    preds = model.predict(Xte)
    probs = model.predict_proba(Xte)[:, 1]  # probability of "Yes" (binary)
 
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    mcc = matthews_corrcoef(y_test, preds)
 
    results.append({
        "ML Model Name": name,
        "Accuracy": round(acc, 4),
        "AUC": round(auc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "MCC": round(mcc, 4),
    })
 
    filename = f"model/{name.replace(' ', '_')}.pkl"
    # compress=3 keeps file sizes GitHub-friendly (Random Forest especially)
    joblib.dump(model, filename, compress=3)
    print(f"Saved {filename}  |  Accuracy={acc:.4f}  AUC={auc:.4f}  MCC={mcc:.4f}")
 

# 6. Save comparison table for the README
results_df = pd.DataFrame(results)
results_df.to_csv("metrics_comparison.csv", index=False)
print("\n=== Comparison Table ===")
print(results_df.to_string(index=False))
