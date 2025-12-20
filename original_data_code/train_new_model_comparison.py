# ======================================================
# 🧠 FINAL MODEL COMPARISON SCRIPT (GPU SAFE + BOTH TABPFN VERSIONS)
# Logistic Regression | Random Forest | XGBoost | TabPFN
# Behavioral vs Behavioral + PV, PU, SAT
# ======================================================

import pandas as pd
import time
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, matthews_corrcoef
from tabpfn import TabPFNClassifier

# ======================================================
# 1️⃣ GPU CONFIGURATION — AUTO-DETECT
# ======================================================
try:
    import torch
    tabpfn_device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"✅ TabPFN device set to: {tabpfn_device}")
    if tabpfn_device == "cuda":
        print(f"🔹 Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ CUDA not available — running on CPU (slower).")
except Exception as e:
    print(f"⚠️ Torch not detected or GPU check failed: {e}")
    tabpfn_device = "cpu"

# ======================================================
# 2️⃣ LOAD DATASET
# ======================================================
df = pd.read_csv(r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn\seller_features.csv")

behavioral = [
    'gmv', 'unique_buyers', 'repeat_buyer_rate',
    'late_rate', 'avg_late_days', 'cancel_rate', 'tenure_months'
]
perceptual = ['perceived_value', 'platform_usability', 'satisfaction']
target = 'churn_90d'

# ======================================================
# 3️⃣ HELPER FUNCTION FOR METRICS
# ======================================================
def evaluate_model(name, model, X_train, X_test, y_train, y_test, scale=False):
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    start = time.time()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred

    end = time.time()
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 3),
        "F1": round(f1_score(y_test, y_pred), 3),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 3),
        "MCC": round(matthews_corrcoef(y_test, y_pred), 3),
        "Time (sec)": round(end - start, 2)
    }

# ======================================================
# 4️⃣ SPLIT DATA
# ======================================================
Xb = df[behavioral].fillna(0)
Xp = df[behavioral + perceptual].fillna(0)
y = df[target].astype(int)

Xb_train, Xb_test, y_train, y_test = train_test_split(
    Xb, y, test_size=0.3, stratify=y, random_state=42
)
Xp_train, Xp_test, _, _ = train_test_split(
    Xp, y, test_size=0.3, stratify=y, random_state=42
)

# ======================================================
# 5️⃣ DEFINE MODELS
# ======================================================
logit = LogisticRegression(max_iter=300, class_weight="balanced")
rf = RandomForestClassifier(
    n_estimators=400, min_samples_leaf=2,
    class_weight="balanced_subsample", random_state=42
)
xgb = XGBClassifier(
    n_estimators=300, learning_rate=0.05, max_depth=5,
    subsample=0.8, colsample_bytree=0.8,
    use_label_encoder=False, eval_metric='logloss', random_state=42
)

# ======================================================
# 6️⃣ TRAIN & EVALUATE
# ======================================================
results = []

# Logistic Regression
results.append(evaluate_model("Logistic Regression (Behavioral only)", logit, Xb_train, Xb_test, y_train, y_test, scale=True))
results.append(evaluate_model("Logistic Regression (+PV, PU, SAT)", logit, Xp_train, Xp_test, y_train, y_test, scale=True))

# Random Forest
results.append(evaluate_model("Random Forest (Behavioral only)", rf, Xb_train, Xb_test, y_train, y_test))
results.append(evaluate_model("Random Forest (+PV, PU, SAT)", rf, Xp_train, Xp_test, y_train, y_test))

# XGBoost
results.append(evaluate_model("XGBoost (Behavioral only)", xgb, Xb_train, Xb_test, y_train, y_test))
results.append(evaluate_model("XGBoost (+PV, PU, SAT)", xgb, Xp_train, Xp_test, y_train, y_test))

# ======================================================
# 7️⃣ TABPFN (Behavioral only)
# ======================================================
try:
    start = time.time()
    tabpfn_b = TabPFNClassifier(device=tabpfn_device)
    tabpfn_b.fit(Xb_train.values, y_train.values)
    y_pred_tabpfn_b = tabpfn_b.predict(Xb_test.values)
    end = time.time()

    y_prob_tabpfn_b = tabpfn_b.predict_proba(Xb_test.values)[:, 1]

    results.append({
        "Model": "TabPFN (Behavioral only)",
        "Accuracy": round(accuracy_score(y_test, y_pred_tabpfn_b), 3),
        "F1": round(f1_score(y_test, y_pred_tabpfn_b), 3),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob_tabpfn_b), 3),
        "MCC": round(matthews_corrcoef(y_test, y_pred_tabpfn_b), 3),
        "Time (sec)": round(end - start, 2)
    })
except Exception as e:
    print(f"⚠️ TabPFN (Behavioral only) failed: {e}")
    results.append({
        "Model": "TabPFN (Behavioral only)",
        "Accuracy": None, "F1": None, "ROC-AUC": None,
        "MCC": None, "Time (sec)": None
    })

# ======================================================
# 8️⃣ TABPFN (+PV, PU, SAT)
# ======================================================
try:
    start = time.time()
    tabpfn = TabPFNClassifier(device=tabpfn_device)
    tabpfn.fit(Xp_train.values, y_train.values)
    y_pred_tabpfn = tabpfn.predict(Xp_test.values)
    end = time.time()

    y_prob_tabpfn = tabpfn.predict_proba(Xp_test.values)[:, 1]

    results.append({
        "Model": "TabPFN (+PV, PU, SAT)",
        "Accuracy": round(accuracy_score(y_test, y_pred_tabpfn), 3),
        "F1": round(f1_score(y_test, y_pred_tabpfn), 3),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob_tabpfn), 3),
        "MCC": round(matthews_corrcoef(y_test, y_pred_tabpfn), 3),
        "Time (sec)": round(end - start, 2)
    })
except Exception as e:
    print(f"⚠️ TabPFN (+PV, PU, SAT) failed: {e}")
    results.append({
        "Model": "TabPFN (+PV, PU, SAT)",
        "Accuracy": None, "F1": None, "ROC-AUC": None,
        "MCC": None, "Time (sec)": None
    })

# ======================================================
# 9️⃣ SHOW & SAVE RESULTS
# ======================================================
table = pd.DataFrame(results)
print("\n=== 🧩 FINAL MODEL PERFORMANCE COMPARISON (GPU MODE) ===\n")
print(table.to_string(index=False))

output_path = r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn\new_model_comparison_results.csv"
table.to_csv(output_path, index=False)
print(f"\n✅ Results saved to: {output_path}")
