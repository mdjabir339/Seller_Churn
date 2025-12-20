# ======================================================
# 🔍 FEATURE IMPORTANCE & COEFFICIENT ANALYSIS
# ======================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1️⃣ Load your dataset
df = pd.read_csv(r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn\seller_features.csv")

# 2️⃣ Define feature sets
behavioral = ['gmv','unique_buyers','repeat_buyer_rate','late_rate','avg_late_days','cancel_rate','tenure_months']
perceptual = ['perceived_value','platform_usability','satisfaction']
target = 'churn_90d'

X = df[behavioral + perceptual].fillna(0)
y = df[target].astype(int)

# 3️⃣ Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

# 4️⃣ Logistic Regression
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

logit = LogisticRegression(max_iter=300, class_weight="balanced")
logit.fit(X_train_s, y_train)
coef = pd.Series(logit.coef_[0], index=X.columns).sort_values(ascending=False)

# 5️⃣ Random Forest
rf = RandomForestClassifier(
    n_estimators=400,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42
)
rf.fit(X_train, y_train)
rf_importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

# 6️⃣ XGBoost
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
xgb.fit(X_train, y_train)
xgb_importance = pd.Series(xgb.feature_importances_, index=X.columns).sort_values(ascending=False)

# 7️⃣ Combine for display
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'RandomForest': rf_importance,
    'XGBoost': xgb_importance,
    'LogisticRegression': coef
}).set_index('Feature')

print("\n=== Feature Importance Summary ===")
print(importance_df.round(3))

# 8️⃣ Visualization
sns.set(style="whitegrid", font_scale=1.0)
fig, axes = plt.subplots(1, 3, figsize=(15,6), sharey=True)

# Logistic Regression
sns.barplot(x=importance_df['LogisticRegression'], y=importance_df.index, ax=axes[0], palette="coolwarm")
axes[0].set_title("Logistic Regression Coefficients")
axes[0].set_xlabel("Coefficient (±)")

# Random Forest
sns.barplot(x=importance_df['RandomForest'], y=importance_df.index, ax=axes[1], palette="viridis")
axes[1].set_title("Random Forest Feature Importance")
axes[1].set_xlabel("Importance Score")

# XGBoost
sns.barplot(x=importance_df['XGBoost'], y=importance_df.index, ax=axes[2], palette="mako")
axes[2].set_title("XGBoost Feature Importance")
axes[2].set_xlabel("Importance Score")

plt.tight_layout()
plt.savefig("feature_importance_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

print("\n✅ Feature importance chart saved as 'feature_importance_comparison.png'")
