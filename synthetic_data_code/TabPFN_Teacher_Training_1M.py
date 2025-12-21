import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNClassifier

# ---------------------------------------------------
# 1. Load your 1M seller dataset
# ---------------------------------------------------
DATA_PATH = r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn\seller_features_1m_v5_with_probs.csv"

df = pd.read_csv(DATA_PATH)
print("Loaded:", DATA_PATH)
print(df.shape)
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
    "perceived_value",       # <-- added
    "platform_usability",    # <-- added
    "satisfaction",          # <-- added
]

target_col = "churn_90d"

X_full = df[feature_cols].astype("float32").values
y_full = df[target_col].astype("int64").values

n_rows, n_features = X_full.shape
print(f"Full X shape: {X_full.shape}, y shape: {y_full.shape}")

# ---------------------------------------------------
# 3. GPU check
# ---------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("CUDA available:", torch.cuda.is_available())
print("Using device:", device)

# ---------------------------------------------------
# 4. Take an 8000-row GPU sample for TabPFN teacher
# ---------------------------------------------------
MAX_TRAIN = 8000

rng = np.random.default_rng(42)
idx = rng.choice(n_rows, size=MAX_TRAIN, replace=False)

X_teacher = X_full[idx]
y_teacher = y_full[idx]

print(f"Teacher sample shape: {X_teacher.shape}")

# ---------------------------------------------------
# 5. Train TabPFN teacher
# ---------------------------------------------------
teacher = TabPFNClassifier(device=device)
teacher.fit(X_teacher, y_teacher)

# ---------------------------------------------------
# 6. Predict probabilities on ALL 1M rows in SAFE BATCHES
# ---------------------------------------------------
BATCH_SIZE = 4000  # adjust to 2000 if VRAM error

all_probs = np.zeros(n_rows, dtype="float32")

print("\nPredicting TabPFN probabilities in batches...")
for start in range(0, n_rows, BATCH_SIZE):
    end = min(start + BATCH_SIZE, n_rows)

    batch = X_full[start:end]
    probs = teacher.predict_proba(batch)[:, 1].astype("float32")

    all_probs[start:end] = probs

    print(f"  Done rows {start} – {end-1}")

# ---------------------------------------------------
# 7. Save the file
# ---------------------------------------------------
df["churn_prob_tabpfn_pv_pu_sat"] = all_probs

OUT_PATH = r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn\seller_features_1m_v5_with_tabpfn_full_features.csv"
df.to_csv(OUT_PATH, index=False)

print("\n✅ Saved TabPFN teacher probabilities to:", OUT_PATH)
