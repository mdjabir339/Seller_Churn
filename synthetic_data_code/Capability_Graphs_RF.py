# =========================================================
# FINAL: Capability Graphs (ROC | PR | Calibration) for RF
# =========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.calibration import calibration_curve
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------
# 1. Load dataset (SAME as table code)
# ---------------------------------------------------
PATH = "Final_seller_features_1m_realistic_v5_with_tabpfn.csv"
df = pd.read_csv(PATH)
print("Loaded:", PATH)
print("Shape:", df.shape)

# ---------------------------------------------------
# 2. Define columns (SAME as table code)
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

all_feature_cols = sorted(set(feat_full_teacher))

# ---------------------------------------------------
# 3. Validate + clean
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
# 4. Model definition (SAME as table code)
# ---------------------------------------------------
rf_proto = RandomForestClassifier(
    n_estimators=400,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)

# ---------------------------------------------------
# 5. Fit + predict proba helper (safe)
# ---------------------------------------------------
def fit_predict_proba(model, feature_cols):
    X_train = df.loc[train_idx, feature_cols].astype("float32").values
    X_test  = df.loc[test_idx, feature_cols].astype("float32").values

    m = clone(model)
    m.fit(X_train, y_train)

    if not hasattr(m, "predict_proba"):
        raise ValueError(f"{type(m)} does not support predict_proba().")

    return m.predict_proba(X_test)[:, 1]

# ---------------------------------------------------
# 6. Get probabilities for the 3 configurations
# ---------------------------------------------------
y_prob_beh = fit_predict_proba(rf_proto, feat_behav)
y_prob_pv  = fit_predict_proba(rf_proto, feat_behav_perc)
y_prob_tch = fit_predict_proba(rf_proto, feat_full_teacher)

prob_dict = {
    "Behavioural (RF)": y_prob_beh,
    "+PV, PU, SAT (RF)": y_prob_pv,
    "Full + Teacher (RF)": y_prob_tch
}

# ---------------------------------------------------
# 7. ROC Curve (save 300 DPI)
# ---------------------------------------------------
plt.figure(figsize=(7,6))
for label, y_prob in prob_dict.items():
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{label} (AUC={roc_auc:.3f})")

plt.plot([0,1], [0,1], "--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison (RF)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("roc_curve_rf.png", dpi=300, bbox_inches="tight")
plt.show()

# ---------------------------------------------------
# 8. Precision–Recall Curve (save 300 DPI)
# ---------------------------------------------------
plt.figure(figsize=(7,6))
for label, y_prob in prob_dict.items():
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    plt.plot(recall, precision, label=f"{label} (AP={ap:.3f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curve Comparison (RF)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("pr_curve_rf.png", dpi=300, bbox_inches="tight")
plt.show()

# ---------------------------------------------------
# 9. Calibration Curve (save 300 DPI)
# ---------------------------------------------------
plt.figure(figsize=(7,6))
for label, y_prob in prob_dict.items():
    frac_pos, mean_pred = calibration_curve(
        y_test, y_prob, n_bins=10, strategy="uniform"
    )
    plt.plot(mean_pred, frac_pos, marker="o", label=label)

plt.plot([0,1], [0,1], "--", color="gray")
plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Positives")
plt.title("Calibration Curve (RF)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("calibration_curve_rf.png", dpi=300, bbox_inches="tight")
plt.show()

print("\nSaved figures:")
print(" - roc_curve_rf.png")
print(" - pr_curve_rf.png")
print(" - calibration_curve_rf.png")
