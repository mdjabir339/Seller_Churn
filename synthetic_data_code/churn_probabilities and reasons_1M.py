import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# 1. Load your 1M-seller dataset
path_in = "seller_features_1m_v5_with_tabpfn_full_features.csv"  # adjust if needed
df = pd.read_csv(path_in)
print("Loaded:", path_in)
print("Shape:", df.shape)
print(df.head(3))

# 2. Define feature columns
behavioral = [
    "gmv",
    "unique_buyers",
    "repeat_buyer_rate",
    "late_rate",
    "avg_late_days",
    "cancel_rate",
    "tenure_months",
]

perceptual = ["perceived_value", "platform_usability", "satisfaction"]

feature_cols = behavioral + perceptual
target_col = "churn_90d"   # change if your label column name is different

# Quick check – will raise error if any column is missing
missing = [c for c in feature_cols + [target_col] if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in dataframe: {missing}")

X = df[feature_cols]
y = df[target_col]

print("\nUsing features:", feature_cols)
print("Target column:", target_col)

# 3. Train Random Forest (+PV, PU, SAT) on ALL rows
rf = RandomForestClassifier(
    n_estimators=400,
    random_state=42,
    n_jobs=-1,
)
print("\nTraining Random Forest (+PV, PU, SAT)...")
rf.fit(X, y)
print("RF training done.")

# 4. Predict churn probability for each seller
df["rf_churn_probability"] = rf.predict_proba(X)[:, 1]

# 5. Map probability + PV/PU/SAT into a churn reason
def rf_churn_reason(row):
    prob = row["rf_churn_probability"]

    # Rule 1: low probability → likely to stay
    if prob < 0.5:
        return "Likely to Stay"

    # Rule 2: high probability → weakest construct drives churn
    pv = row["perceived_value"]
    pu = row["platform_usability"]
    sat = row["satisfaction"]

    lowest = min(pv, pu, sat)

    if lowest == pv:
        return "Low Perceived Value"
    elif lowest == pu:
        return "Low Platform Usability"
    else:
        return "Low Satisfaction"

print("\nAssigning churn reasons...")
df["rf_churn_reason"] = df.apply(rf_churn_reason, axis=1)

# 6. Save full CSV with all original columns + RF probability + reason
path_out = "seller_features_1m_v5_with_rf_pv_pu_sat_probs.csv"
df.to_csv(path_out, index=False)

print("\n✅ Saved full file with RF probabilities and reasons to:")
print(path_out)
print("\nSample rows:")
print(df[["seller_id", "rf_churn_probability", "rf_churn_reason"]].head())