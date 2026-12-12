
# ==============================================
# RevenueIQ - AI Predictive Lead Scoring
# ==============================================

import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# ==============================================
# 1. LOAD DATA
# ==============================================

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "sales_data.csv")

df["Lead_Date"] = pd.to_datetime(df["Lead_Date"])

df = df.sort_values("Lead_Date").reset_index(drop=True)

print("Dataset loaded successfully")
print("Total records:", len(df))

# ==============================================
# 2. FEATURE SELECTION
# ==============================================

categorical_features = [
    "Lead_Source",
    "Campaign",
    "Sales_Advisor",
    "Product"
]

numerical_features = [
    "Speed_to_Lead_Minutes",
    "Contact_Attempts",
    "Contacted"
]

features = categorical_features + numerical_features

target = "Converted"

X = df[features]
y = df[target]

print("\nFeatures:")
print(features)

print("\nOverall conversion rate:")
print(f"{y.mean():.2%}")

# ==============================================
# 3. TRAINING, VALIDATION AND TEST SPLIT
# ==============================================

# Earlier 60% of dates for training
# Next 20% of dates for model selection
# Latest 20% of dates for final testing

dates = df["Lead_Date"].drop_duplicates().sort_values()

cutoff1 = dates.iloc[int(len(dates) * 0.60)]
cutoff2 = dates.iloc[int(len(dates) * 0.80)]

train_mask = df["Lead_Date"] < cutoff1

validation_mask = (
    (df["Lead_Date"] >= cutoff1) &
    (df["Lead_Date"] < cutoff2)
)

test_mask = df["Lead_Date"] >= cutoff2

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_val = X.loc[validation_mask]
y_val = y.loc[validation_mask]

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# ==============================================
# 4. DATA PREPROCESSING
# ==============================================

def create_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_features
            ),
            (
                "numerical",
                StandardScaler(),
                numerical_features
            )
        ]
    )

# ==============================================
# 5. DEFINE MACHINE LEARNING MODELS
# ==============================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=50,
        random_state=42,
        n_jobs=-1
    )
}

# ==============================================
# 6. TRAIN AND COMPARE MODELS
# ==============================================

results = []
trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    roc_auc = roc_auc_score(
        y_val, probabilities
    )

    pr_auc = average_precision_score(
        y_val, probabilities
    )

    results.append({
        "Model": name,
        "Validation_ROC_AUC": roc_auc,
        "Validation_Average_Precision": pr_auc
    })

    trained_models[name] = pipeline

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Validation_Average_Precision",
    ascending=False
)

print("\nMODEL COMPARISON")
print(results_df.round(4).to_string(index=False))

# ==============================================
# 7. SELECT BEST MODEL
# ==============================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nSelected Model:", best_model_name)

# Retrain selected model using training
# and validation data together

X_development = pd.concat([X_train, X_val])
y_development = pd.concat([y_train, y_val])

best_model.fit(X_development, y_development)

# ==============================================
# 8. EVALUATE ON UNSEEN TEST DATA
# ==============================================

test_probability = best_model.predict_proba(
    X_test
)[:, 1]

test_prediction = (
    test_probability >= 0.50
).astype(int)

# ==============================================
# 9. LEAD SCORING AND RANKING
# ==============================================

scored_leads = df.loc[test_mask].copy()

scored_leads["Conversion_Probability"] = (
    test_probability
)

scored_leads["Lead_Score"] = (
    test_probability * 100
).round(2)

# Establish priority thresholds using
# development data rather than test outcomes

development_probability = (
    best_model.predict_proba(X_development)[:, 1]
)

high_threshold = float(
    np.quantile(development_probability, 0.80)
)

medium_threshold = float(
    np.quantile(development_probability, 0.50)
)

scored_leads["Lead_Priority"] = np.select(

    [
        scored_leads["Conversion_Probability"]
        >= high_threshold,

        scored_leads["Conversion_Probability"]
        >= medium_threshold
    ],

    ["High", "Medium"],

    default="Low"
)

scored_leads = scored_leads.sort_values(
    "Conversion_Probability",
    ascending=False
)

# ==============================================
# 10. MODEL EVALUATION AND BUSINESS LIFT
# ==============================================

top_20_count = max(
    1, int(len(scored_leads) * 0.20)
)

top_20 = scored_leads.head(top_20_count)

baseline_conversion = y_test.mean()

top_20_conversion = top_20["Converted"].mean()

lift = (
    top_20_conversion / baseline_conversion
    if baseline_conversion > 0 else 0
)

sales_capture = (
    top_20["Converted"].sum() / y_test.sum()
    if y_test.sum() > 0 else 0
)

metrics = {

    "Best_Model": best_model_name,

    "Training_Records": len(X_development),

    "Testing_Records": len(X_test),

    "Accuracy": accuracy_score(
        y_test, test_prediction
    ),

    "Precision": precision_score(
        y_test, test_prediction,
        zero_division=0
    ),

    "Recall": recall_score(
        y_test, test_prediction,
        zero_division=0
    ),

    "F1_Score": f1_score(
        y_test, test_prediction,
        zero_division=0
    ),

    "ROC_AUC": roc_auc_score(
        y_test, test_probability
    ),

    "Average_Precision": average_precision_score(
        y_test, test_probability
    ),

    "Baseline_Conversion_Rate": float(
        baseline_conversion
    ),

    "Top_20_Conversion_Rate": float(
        top_20_conversion
    ),

    "Top_20_Lift": float(lift),

    "Top_20_Sales_Capture": float(sales_capture),

    "High_Priority_Threshold": high_threshold,

    "Medium_Priority_Threshold": medium_threshold
}

print("\nMODEL PERFORMANCE")

for key, value in metrics.items():
    print(f"{key}: {value}")

# ==============================================
# 11. SAVE MODEL AND OUTPUT FILES
# ==============================================

model_dir = BASE_DIR / "models"

model_dir.mkdir(exist_ok=True)

joblib.dump(
    best_model,
    model_dir / "lead_scoring_model.pkl"
)

scored_leads.to_csv(
    BASE_DIR / "scored_leads.csv",
    index=False
)

results_df.to_csv(
    BASE_DIR / "model_comparison.csv",
    index=False
)

with open(
    model_dir / "model_metrics.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)

print("\nLead scoring completed successfully")

print("Generated files:")
print("models/lead_scoring_model.pkl")
print("models/model_metrics.json")
print("scored_leads.csv")
print("model_comparison.csv")
