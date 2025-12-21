import time
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, matthews_corrcoef
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# ---------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------
PATH = "Final_seller_features_1m_realistic_v5_with_tabpfn.csv"
df = pd.read_csv(PATH)

print("Loaded:", PATH)
print("Shape:", df.shape)

# ---------------------------------------------------
# 2. Define columns
# ---------------------------------------------------
behavioral = [
    "gmv", "unique_buyers", "repeat_buyer_rate",
    "late_rate", "avg_late_days", "cancel_rate", "tenure_months",
]

perceptual = ["perceived_value", "platform_usability", "satisfaction"]

teacher_feature = ["churn_prob_tabpfn_pv_pu_sat"]
target = "churn_90d"

feat_behav = behavioral
feat_behav_perc = behavioral + perceptual
feat_full_teacher = behavioral + perceptual + teacher_feature

all_feature_cols = sorted(set(feat_full_teacher) | set(feat_behav) | set(feat_behav_perc))

# ---------------------------------------------------
# 3. Validate columns + clean
# ---------------------------------------------------
missing = [c for c in (all_feature_cols + [target]) if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in CSV: {missing}")

df = df[all_feature_cols + [target]].copy()

for c in all_feature_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.dropna(subset=[target])
df[all_feature_cols] = df[all_feature_cols].fillna(0)

y = df[target].astype(int).values
N = len(df)
indices = np.arange(N)

train_idx, test_idx, y_train, y_test = train_test_split(
    indices, y, test_size=0.3, stratify=y, random_state=42
)

print("Final rows:", N)
print("Train:", len(train_idx), "Test:", len(test_idx))

# ---------------------------------------------------
# 4. Evaluation helper (clone model each time)
# ---------------------------------------------------
def evaluate_model(name, feature_cols, model):
    X_train = df.loc[train_idx, feature_cols].astype("float32").values
    X_test  = df.loc[test_idx, feature_cols].astype("float32").values

    m = clone(model)

    start = time.time()
    m.fit(X_train, y_train)
    elapsed = time.time() - start

    y_pred = m.predict(X_test)
    y_prob = m.predict_proba(X_test)[:, 1]

    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "F1": round(f1_score(y_test, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
        "MCC": round(matthews_corrcoef(y_test, y_pred), 4),
        "Time_sec": round(elapsed, 2),
    }

# ---------------------------------------------------
# 5. Model definitions
# ---------------------------------------------------
logit = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=300, class_weight="balanced", n_jobs=-1))
])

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
results.append(evaluate_model("Logistic Regression (Behavioural)", feat_behav, logit))
results.append(evaluate_model("Random Forest (Behavioural)", feat_behav, rf_proto))
results.append(evaluate_model("XGBoost (Behavioural)", feat_behav, xgb_proto))
results.append(evaluate_model("Random Forest (+PV, PU, SAT)", feat_behav_perc, rf_proto))
results.append(evaluate_model("XGBoost (+PV, PU, SAT)", feat_behav_perc, xgb_proto))
results.append(evaluate_model("Random Forest (Full + Teacher)", feat_full_teacher, rf_proto))
results.append(evaluate_model("XGBoost (Full + Teacher)", feat_full_teacher, xgb_proto))

results_df = pd.DataFrame(results)
print("\n=== FINAL COMPARISON TABLE ===")
print(results_df)

out_file = "Model_Final_seller_features_1m_realistic_v5_with_tabpfn.csv"
results_df.to_csv(out_file, index=False)
print("\nSaved comparison to:", out_file)
