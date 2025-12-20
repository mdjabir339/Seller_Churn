# ======================================================
# 🔮 PREDICT SELLER CHURN PROBABILITY + MAIN CHURN REASON (FINAL VERSION)
# ======================================================

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# 1️⃣ Load dataset
df = pd.read_csv(r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn\seller_features.csv")

# 2️⃣ Define features and target column
behavioral = ['gmv','unique_buyers','repeat_buyer_rate','late_rate',
              'avg_late_days','cancel_rate','tenure_months']
perceptual = ['perceived_value','platform_usability','satisfaction']
target = 'churn_90d'

X = df[behavioral + perceptual].fillna(0)
y = df[target].astype(int)

# 3️⃣ Train/test split (same as your training setup)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# 4️⃣ Train Random Forest model (same structure as before)
model = RandomForestClassifier(
    n_estimators=400,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42
)
model.fit(X_train, y_train)

# 5️⃣ Predict churn probabilities for all sellers
df['churn_probability'] = model.predict_proba(X)[:, 1]

# 6️⃣ Assign churn reason only for sellers with high probability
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

df['churn_reason'] = df.apply(find_reason, axis=1)

# 7️⃣ Save new dataset
output_path = r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn\seller_features_with_churn_reason.csv"
df.to_csv(output_path, index=False)

print("\n✅ New dataset created successfully!")
print(f"📁 File saved at: {output_path}")

# 8️⃣ Preview first few rows
print("\nExample output:")
print(df[['seller_id','churn_probability','churn_reason']].head(10))

# 9️⃣ Optional: show top 5 highest-risk sellers
top_risk = df.sort_values('churn_probability', ascending=False).head(5)
print("\n⚠️ Top 5 highest-risk sellers:")
print(top_risk[['seller_id','churn_probability','churn_reason']])
