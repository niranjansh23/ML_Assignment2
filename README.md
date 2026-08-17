# Telco Customer Churn — Classification Model Comparison

## a. Problem Statement

Customer churn — when a subscriber stops using a company's service — is one of
the most expensive problems in the telecom industry, since acquiring a new
customer typically costs far more than retaining an existing one. This project
builds and compares multiple classification models to predict whether a given
telecom customer will churn (`Yes`) or not (`No`), based on their account
details, subscribed services, and billing information. The goal is to identify
which model best distinguishes at-risk customers so a business could
proactively target them with retention offers.

## b. Dataset Description

**Dataset:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample dataset, via Kaggle)

- **Instances:** 7,043 customers
- **Features:** 19 predictive features (after dropping the `customerID`
  identifier column), covering:
  - **Demographics:** gender, senior citizen status, partner, dependents
  - **Account info:** tenure (months), contract type, paperless billing,
    payment method, monthly charges, total charges
  - **Services subscribed:** phone service, multiple lines, internet service
    type, online security, online backup, device protection, tech support,
    streaming TV, streaming movies
- **Target:** `Churn` — binary (`Yes` / `No`)
- **Class balance:** 73.5% No / 26.5% Yes (moderately imbalanced)
- **Preprocessing applied:**
  - `TotalCharges` was stored as text with 11 blank values for brand-new
    customers (`tenure = 0`); converted to numeric and filled with 0
  - Categorical features one-hot encoded
  - Features scaled (StandardScaler) for Logistic Regression and kNN
  - 80/20 stratified train/test split (`random_state=42`)

## c. GitHub Repository Link

[https://github.com/niranjansh23/ML_Assignment2](https://github.com/niranjansh23/ML_Assignment2)

## d. Models Used

All 5 models were trained on the same preprocessed dataset and evaluated on
the same held-out 20% test split.

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.807 | 0.842 | 0.658 | 0.567 | 0.609 | 0.484 |
| Decision Tree | 0.726 | 0.647 | 0.484 | 0.479 | 0.481 | 0.295 |
| kNN | 0.773 | 0.807 | 0.576 | 0.548 | 0.562 | 0.409 |
| Naive Bayes | 0.656 | 0.810 | 0.427 | 0.866 | 0.572 | 0.395 |
| Random Forest (Ensemble) | 0.806 | 0.844 | 0.670 | 0.532 | 0.593 | 0.474 |

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Strong, well-balanced performance across every metric. Churn is reasonably linearly separable from features like contract type and tenure, which suits this model well. Best MCC among all 5 models. |
| Decision Tree | Weakest performer overall, with the lowest AUC (0.647) and MCC (0.295). A single unpruned tree overfits to the training data and generalizes poorly compared to the ensemble version. |
| kNN | Solid mid-tier performance. Sensitive to feature scaling (which was applied) and to the choice of k; distance-based similarity captures some churn patterns but not as well as the linear or ensemble models. |
| Naive Bayes | Lowest accuracy and precision, but by far the highest recall (0.866) — it flags most true churners, at the cost of many false positives. Its independence assumption between features (e.g. contract type and monthly charges are correlated) doesn't hold here, which hurts precision. |
| Random Forest (Ensemble) | Best AUC (0.844) and near-best accuracy, benefiting from averaging across many trees to reduce the overfitting seen in the single Decision Tree. Comparable overall to Logistic Regression. |
| **Overall Winner for this dataset** | **Logistic Regression** — highest MCC (0.484) and F1 (0.609), essentially tied with Random Forest on accuracy and AUC, while being simpler and faster to train. If the business priority were maximizing recall (catching as many churners as possible even at the cost of false alarms), **Naive Bayes** would be the better choice instead. |

## Repository Structure

```
project-folder/
├── app.py                                    # Streamlit demo app
├── requirements.txt
├── README.md
├── test_data.csv                             # held-out test split (20%)
├── WA_Fn-UseC_-Telco-Customer-Churn.csv       # full source dataset
└── model/
    ├── model.py                              # training script (all 5 models)
    ├── Logistic_Regression.pkl
    ├── Decision_Tree.pkl
    ├── kNN.pkl
    ├── Naive_Bayes.pkl
    ├── Random_Forest.pkl
    ├── scaler.pkl
    ├── encoder_columns.pkl
    ├── label_encoder.pkl
    └── categorical_columns.pkl
```

## Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload `test_data.csv` in the app, pick a model from the dropdown, and view
its accuracy, AUC, precision, recall, F1, MCC, confusion matrix, and
classification report.

## Live App

Streamlit Community Cloud link: [Streamlit](https://mlassignment2-3vmszvev5bm9dguamrjbti.streamlit.app/)
