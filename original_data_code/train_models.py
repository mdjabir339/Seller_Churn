# ======================================================
# SELLER CHURN MODEL COMPARISON
# Logistic Regression | Random Forest | XGBoost
# Behavioral vs Behavioral + Perceptual (PV, PU, SAT)
# ======================================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, matthews_corrcoef
from xgboost import XGBClassifier

# 1️⃣ Load dataset
df = pd.read_csv(r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn\seller_features.csv")

# 2️⃣ Define feature sets
behavioral = ['gmv','unique_buyers','repeat_buyer_rate','late_rate','avg_late_days','cancel_rate','tenure_months']
perceptual = ['perceived_value','platform_usability','satisfaction']
target = 'churn_90d'

# 3️⃣ Helper function for model evaluation
def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 3),
        "F1": round(f1_score(y_test, y_pred), 3),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 3),
        "MCC": round(matthews_corrcoef(y_test, y_pred), 3)
    }

# 4️⃣ Prepare datasets
Xb = df[behavioral].fillna(0)
Xp = df[behavioral + perceptual].fillna(0)
y = df[target].astype(int)

Xb_train, Xb_test, y_train, y_test = train_test_split(Xb, y, test_size=0.3, stratify=y, random_state=42)
Xp_train, Xp_test, _, _ = train_test_split(Xp, y, test_size=0.3, stratify=y, random_state=42)

# 5️⃣ Initialize models
logit = LogisticRegression(max_iter=300, class_weight="balanced")
rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample", random_state=42)
xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)

# 6️⃣ Train & evaluate all combinations
results = []
scaler = StandardScaler()

# Logistic Regression
Xb_train_s = scaler.fit_transform(Xb_train)
Xb_test_s = scaler.transform(Xb_test)
Xp_train_s = scaler.fit_transform(Xp_train)
Xp_test_s = scaler.transform(Xp_test)

results.append(evaluate_model("Logistic Regression (Behavioral only)", logit, Xb_train_s, Xb_test_s, y_train, y_test))
results.append(evaluate_model("Logistic Regression (+PV, PU, SAT)", logit, Xp_train_s, Xp_test_s, y_train, y_test))

# Random Forest
results.append(evaluate_model("Random Forest (Behavioral only)", rf, Xb_train, Xb_test, y_train, y_test))
results.append(evaluate_model("Random Forest (+PV, PU, SAT)", rf, Xp_train, Xp_test, y_train, y_test))

# XGBoost
results.append(evaluate_model("XGBoost (Behavioral only)", xgb, Xb_train, Xb_test, y_train, y_test))
results.append(evaluate_model("XGBoost (+PV, PU, SAT)", xgb, Xp_train, Xp_test, y_train, y_test))

# 7️⃣ Display results
table = pd.DataFrame(results)
print("\n=== MODEL PERFORMANCE COMPARISON ===\n")
print(table.to_string(index=False))

# 8️⃣ Save results to CSV
table.to_csv("model_comparison_results_xgb.csv", index=False)
print("\nResults saved to: model_comparison_results_xgb.csv")
