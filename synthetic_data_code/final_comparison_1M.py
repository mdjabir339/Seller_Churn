import time
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# ---------------------------------------------------
# 1. Load dataset (full features + teacher prob)
# ---------------------------------------------------
PATH = "seller_features_1m_v5_with_tabpfn_full_features.csv"
df = pd.read_csv(PATH)

print("Loaded:", PATH)
print("Shape:", df.shape)
print(df.head(3))

# ---------------------------------------------------
# 2. Define columns
# ---------------------------------------------------
# Behavioural features
behavioral = [
    "gmv",
    "unique_buyers",
    "repeat_buyer_rate",
    "late_rate",
    "avg_late_days",
    "cancel_rate",
    "tenure_months",
]

# Perceptual features (PV, PU, SAT)
perceptual = [
    "perceived_value",
    "platform_usability",
    "satisfaction",
]

# Teacher probability column from TabPFN (PV, PU, SAT version)
teacher_feature = ["churn_prob_tabpfn_pv_pu_sat"]

target = "churn_90d"  # 0/1 target

# Feature sets
feat_behav = behavioral
feat_behav_perc = behavioral + perceptual
feat_full_teacher = behavioral + perceptual + teacher_feature

# union of all columns we will ever use
all_feature_cols = list(
    sorted(set(feat_behav) | set(feat_behav_perc) | set(feat_full_teacher))
)

# ---------------------------------------------------
# 3. Clean & prepare global X, y
# ---------------------------------------------------
df = df[all_feature_cols + [target]].copy()

# numeric conversion for all features
for c in all_feature_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# drop rows with missing target
df = df.dropna(subset=[target])

# fill remaining NaNs in features
df[all_feature_cols] = df[all_feature_cols].fillna(0)

y = df[target].astype(int).values
N = len(df)
indices = np.arange(N)

# same split for all models
train_idx, test_idx, y_train, y_test = train_test_split(
    indices,
    y,
    test_size=0.3,
    stratify=y,
    random_state=42,
)

print("Final number of rows:", N)
print("Train size:", len(train_idx), "Test size:", len(test_idx))

# ---------------------------------------------------
# 4. Helper to evaluate a model on a given feature set
# ---------------------------------------------------
def evaluate_model(name, feature_cols, model):
    X_train = df.loc[train_idx, feature_cols].astype("float32").values
    X_test = df.loc[test_idx, feature_cols].astype("float32").values

    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 5),
        "F1": round(f1_score(y_test, y_pred), 5),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 5),
        "MCC": round(matthews_corrcoef(y_test, y_pred), 5),
        "Time_sec": round(elapsed, 2),
    }

# ---------------------------------------------------
# 5. Define model prototypes
# ---------------------------------------------------
logit = LogisticRegression(
    max_iter=300,
    class_weight="balanced",
    n_jobs=-1,
)

rf_proto = RandomForestClassifier(
    n_estimators=400,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)

xgb_proto = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    n_jobs=-1,
    random_state=42,
)

# ---------------------------------------------------
# 6. Run all experiments
# ---------------------------------------------------
results = []

# 1) Logistic Regression (Behavioral only)
results.append(
    evaluate_model("Logistic (Behavioral)", feat_behav, logit)
)

# 2) Random Forest (Behavioral only)
results.append(
    evaluate_model("RF (Behavioral)", feat_behav, rf_proto)
)

# 3) XGBoost (Behavioral only)
results.append(
    evaluate_model("XGB (Behavioral)", feat_behav, xgb_proto)
)

# 4) Random Forest (Behavioral + PV, PU, SAT)
results.append(
    evaluate_model("RF (Behavioral + PV,PU,SAT)", feat_behav_perc, rf_proto)
)

# 5) XGBoost (Behavioral + PV, PU, SAT)
results.append(
    evaluate_model("XGB (Behavioral + PV,PU,SAT)", feat_behav_perc, xgb_proto)
)

# 6) Random Forest (Full + Teacher)
results.append(
    evaluate_model("RF (Full + Teacher)", feat_full_teacher, rf_proto)
)

# 7) XGBoost (Full + Teacher)
results.append(
    evaluate_model("XGB (Full + Teacher)", feat_full_teacher, xgb_proto)
)

results_df = pd.DataFrame(results)
print("\n=== FINAL COMPARISON TABLE ===")
print(results_df)

# ---------------------------------------------------
# 7. Save comparison table
# ---------------------------------------------------
out_file = "model_performance_all_models_with_time.csv"
results_df.to_csv(out_file, index=False)
print(f"\nSaved comparison to: {out_file}")