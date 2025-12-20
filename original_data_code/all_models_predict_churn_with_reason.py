# ======================================================
# 🔮 ALL MODELS SELLER CHURN PREDICTION + REASON GENERATOR
# Random Forest | XGBoost | TabPFN (GPU Auto-detect)
# Output: all_models_seller_features_with_churn_reason.csv
# ======================================================

import pandas as pd
import torch
import time
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from tabpfn import TabPFNClassifier
import matplotlib.pyplot as plt

# ======================================================
# 1️⃣ LOAD DATA
# ======================================================
print("\n📂 Loading dataset...")
df = pd.read_csv(r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn\seller_features.csv")

behavioral = ['gmv','unique_buyers','repeat_buyer_rate','late_rate',
              'avg_late_days','cancel_rate','tenure_months']
perceptual = ['perceived_value','platform_usability','satisfaction']
target = 'churn_90d'

X = df[behavioral + perceptual].fillna(0)
y = df[target].astype(int)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# ======================================================
# 2️⃣ HELPER FUNCTION TO ASSIGN CHURN REASON
# ======================================================
def find_reason(row):
    pv, pu, sat = row['perceived_value'], row['platform_usability'], row['satisfaction']
    prob = row['churn_probability']
    if prob < 0.5:
        return "Likely to Stay"
    else:
        lowest = min(pv, pu, sat)
        if lowest == pv:
            return "Low Perceived Value"
        elif lowest == pu:
            return "Low Platform Usability"
        else:
            return "Low Satisfaction"

# ======================================================
# 3️⃣ RANDOM FOREST MODEL
# ======================================================
print("\n🌲 Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=400, min_samples_leaf=2,
    class_weight="balanced_subsample", random_state=42
)
rf.fit(X_train, y_train)
rf_prob = rf.predict_proba(X)[:, 1]
print("✅ Random Forest done.")

# ======================================================
# 4️⃣ XGBOOST MODEL
# ======================================================
print("\n⚡ Training XGBoost...")
xgb = XGBClassifier(
    n_estimators=300, learning_rate=0.05, max_depth=5,
    subsample=0.8, colsample_bytree=0.8,
    use_label_encoder=False, eval_metric='logloss', random_state=42
)
xgb.fit(X_train, y_train)
xgb_prob = xgb.predict_proba(X)[:, 1]
print("✅ XGBoost done.")

# ======================================================
# 5️⃣ TABPFN MODEL (Auto GPU Detection)
# ======================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n🤖 Training TabPFN on {device}...")
tabpfn = TabPFNClassifier(device=device)

start = time.time()
tabpfn.fit(X_train.values, y_train.values)
end = time.time()
print(f"✅ TabPFN training completed in {round(end - start, 2)} seconds")

tabpfn_prob = tabpfn.predict_proba(X.values)[:, 1]

# ======================================================
# 6️⃣ COMBINE ALL RESULTS INTO ONE DATAFRAME
# ======================================================
df_all = df.copy()
df_all['churn_prob_RF'] = rf_prob
df_all['churn_prob_XGB'] = xgb_prob
df_all['churn_prob_TabPFN'] = tabpfn_prob

# Default model for churn_reason = TabPFN
df_all['churn_probability'] = tabpfn_prob
df_all['churn_reason'] = df_all.apply(find_reason, axis=1)

# ======================================================
# 7️⃣ SAVE FINAL COMBINED FILE
# ======================================================
output_path = r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn\all_models_seller_features_with_churn_reason.csv"
df_all.to_csv(output_path, index=False)

print("\n✅ All models predictions combined successfully!")
print(f"📁 File saved at: {output_path}")

# ======================================================
# 8️⃣ SHOW SAMPLE OUTPUT
# ======================================================
print("\n📊 Example output (first 5 rows):")
print(df_all[['seller_id','churn_prob_RF','churn_prob_XGB','churn_prob_TabPFN','churn_reason']].head())

print("\n⚠️ Top 5 highest-risk sellers (TabPFN):")
top_risk = df_all.sort_values('churn_prob_TabPFN', ascending=False).head(5)
print(top_risk[['seller_id','churn_prob_TabPFN','churn_reason']])

# ======================================================
# 9️⃣ VISUALIZE AVERAGE CHURN PROBABILITIES PER MODEL
# ======================================================
avg_probs = {
    "Random Forest": df_all['churn_prob_RF'].mean(),
    "XGBoost": df_all['churn_prob_XGB'].mean(),
    "TabPFN": df_all['churn_prob_TabPFN'].mean()
}

plt.figure(figsize=(7,5))
plt.bar(avg_probs.keys(), avg_probs.values(), color=['green','orange','purple'])
plt.title("Average Churn Probability by Model", fontsize=14)
plt.ylabel("Mean Predicted Churn Probability")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
