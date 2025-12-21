import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNClassifier

# ---------------------------------------------------
# 1. Load FINAL clean dataset (1M)
# ---------------------------------------------------
DATA_PATH = r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn\Final_seller_features_1m_realistic_v5.csv"
df = pd.read_csv(DATA_PATH)

print("Loaded:", DATA_PATH)
print("Shape:", df.shape)
print(df.head(3))

# ---------------------------------------------------
# 2. Select FULL feature set (Behavioral + PV,PU,SAT)
# ---------------------------------------------------
feature_cols = [
    "gmv",
    "unique_buyers",
    "repeat_buyer_rate",
    "late_rate",
    "avg_late_days",
    "cancel_rate",
    "tenure_months",
    "perceived_value",
    "platform_usability",
    "satisfaction",
]
target_col = "churn_90d"

# Basic column check
missing = [c for c in feature_cols + [target_col] if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in dataset: {missing}")

# Ensure numeric types
for c in feature_cols + [target_col]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Drop rows with missing target, fill feature NaNs
df = df.dropna(subset=[target_col]).copy()
df[feature_cols] = df[feature_cols].fillna(0)

X_full = df[feature_cols].astype("float32").values
y_full = df[target_col].astype("int64").values

n_rows = X_full.shape[0]
print(f"Final usable rows: {n_rows}")

# ---------------------------------------------------
# 3. GPU check
# ---------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("CUDA available:", torch.cuda.is_available())
print("Using device:", device)

# ---------------------------------------------------
# 4. Train TabPFN teacher on a subset (<= 10,000)
# ---------------------------------------------------
MAX_TRAIN = 8000
rng = np.random.default_rng(42)

if n_rows <= MAX_TRAIN:
    idx = np.arange(n_rows)
else:
    idx = rng.choice(n_rows, size=MAX_TRAIN, replace=False)

X_teacher = X_full[idx]
y_teacher = y_full[idx]

print("Teacher sample shape:", X_teacher.shape)

teacher = TabPFNClassifier(device=device)
teacher.fit(X_teacher, y_teacher)

# ---------------------------------------------------
# 5. Predict probabilities for ALL rows in batches
# ---------------------------------------------------
BATCH_SIZE = 4000  # reduce to 2000 if GPU OOM
all_probs = np.zeros(n_rows, dtype="float32")

print("\nPredicting TabPFN probabilities in batches...")
for start in range(0, n_rows, BATCH_SIZE):
    end = min(start + BATCH_SIZE, n_rows)
    batch = X_full[start:end]
    all_probs[start:end] = teacher.predict_proba(batch)[:, 1].astype("float32")
    print(f"  Done rows {start}–{end-1}")

# ---------------------------------------------------
# 6. Save output CSV (adds churn_prob_tabpfn_pv_pu_sat)
# ---------------------------------------------------
df["churn_prob_tabpfn_pv_pu_sat"] = all_probs

OUT_PATH = r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn\Final_seller_features_1m_realistic_v5_with_tabpfn.csv"
df.to_csv(OUT_PATH, index=False)

print("\n✅ Saved:", OUT_PATH)
print("Added column: churn_prob_tabpfn_pv_pu_sat")
