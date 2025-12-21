# =========================================================
# RF (+PV, PU, SAT) -> rf_churn_probability + rf_churn_reason
# =========================================================

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, matthews_corrcoef

# ---------------------------------------------------
# 1) Load dataset
# ---------------------------------------------------
path_in = "Final_seller_features_1m_realistic_v5_with_tabpfn.csv"
df = pd.read_csv(path_in)

print("Loaded:", path_in)
print("Shape:", df.shape)

# ---------------------------------------------------
# 2) Column definitions (MATCH YOUR FILE)
# ---------------------------------------------------
behavioral = [
    "gmv",
    "unique_buyers",
    "repeat_buyer_rate",
    "late_rate",
    "avg_late_days",
    "cancel_rate",
    "tenure_months",
]
perceptual = [
    "perceived_value",
    "platform_usability",
    "satisfaction",
]
feature_cols = behavioral + perceptual
target_col = "churn_90d"

# ---------------------------------------------------
# 3) Validate + clean
# ---------------------------------------------------
missing = [c for c in feature_cols + [target_col] if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in CSV: {missing}")

for c in feature_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df[target_col] = pd.to_numeric(df[target_col], errors="coerce")

df = df.dropna(subset=[target_col]).copy()
df[feature_cols] = df[feature_cols].fillna(0)

X = df[feature_cols].astype("float32")
y = df[target_col].astype(int).values

# ---------------------------------------------------
# 4) Honest split check (recommended)
# ---------------------------------------------------
idx = np.arange(len(df))
train_idx, test_idx, y_train, y_test = train_test_split(
    idx, y, test_size=0.30, stratify=y, random_state=42
)

X_train = X.iloc[train_idx]
X_test  = X.iloc[test_idx]

rf_check = RandomForestClassifier(
    n_estimators=400,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)

print("\n[CHECK] Training RF (+PV, PU, SAT) on TRAIN split...")
rf_check.fit(X_train, y_train)

test_prob = rf_check.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= 0.5).astype(int)

print("\n[CHECK] Test metrics (threshold=0.5):")
print("Accuracy:", round(accuracy_score(y_test, test_pred), 4))
print("F1:", round(f1_score(y_test, test_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, test_prob), 4))
print("MCC:", round(matthews_corrcoef(y_test, test_pred), 4))

# ---------------------------------------------------
# 5) FINAL model fit on ALL data (for probabilities for every seller)
# ---------------------------------------------------
rf_final = RandomForestClassifier(
    n_estimators=400,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)

print("\n[FINAL] Training RF (+PV, PU, SAT) on ALL rows...")
rf_final.fit(X, y)
print("[FINAL] Training complete.")

# ---------------------------------------------------
# 6) Predict RF churn probability for each seller
# ---------------------------------------------------
df["rf_churn_probability"] = rf_final.predict_proba(X)[:, 1]

# ---------------------------------------------------
# 7) Assign RF churn reason (Z-SCORE based, ETHICAL + SCALE-INVARIANT)
# ---------------------------------------------------
# Pre-compute global means/stds (ONCE)
pv_mean, pv_std = df["perceived_value"].mean(), df["perceived_value"].std()
pu_mean, pu_std = df["platform_usability"].mean(), df["platform_usability"].std()
sat_mean, sat_std = df["satisfaction"].mean(), df["satisfaction"].std()

THRESHOLD = 0.5

def rf_churn_reason(row):
    prob = row["rf_churn_probability"]
    if prob < THRESHOLD:
        return "Likely to Stay"

    pv = float(row["perceived_value"])
    pu = float(row["platform_usability"])
    sat = float(row["satisfaction"])

    # z-scores (lower = worse)
    z_pv  = (pv  - pv_mean)  / pv_std
    z_pu  = (pu  - pu_mean)  / pu_std
    z_sat = (sat - sat_mean) / sat_std

    z_scores = {
        "Low Perceived Value": z_pv,
        "Low Platform Usability": z_pu,
        "Low Satisfaction": z_sat,
    }

    # choose most negative deviation
    return min(z_scores, key=z_scores.get)

print("\nAssigning RF churn reasons (z-score based)...")
df["rf_churn_reason"] = df.apply(rf_churn_reason, axis=1)

# ---------------------------------------------------
# 8) Save output (NEW FILE NAME to avoid confusion)
# ---------------------------------------------------
path_out = "Final_seller_features_1m_realistic_v5_with_rf_probs_and_reasons_zscore.csv"
df.to_csv(path_out, index=False)

print("\n✅ Saved:", path_out)

# Safe preview
preview_cols = ["rf_churn_probability", "rf_churn_reason"]
if "seller_id" in df.columns:
    preview_cols = ["seller_id"] + preview_cols

print("\nPreview:")
print(df[preview_cols].head(10))
