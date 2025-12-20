# ======================================================
# 📊 VISUAL ANALYSIS: ALL MODEL CHURN PREDICTIONS
# Input: all_models_seller_features_with_churn_reason.csv
# Output: churn reason distribution + model correlation heatmap
# ======================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ======================================================
# 1️⃣ LOAD DATA
# ======================================================
df = pd.read_csv(r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn\all_models_seller_features_with_churn_reason.csv")

# ======================================================
# 2️⃣ VISUAL 1: CHURN REASON DISTRIBUTION
# ======================================================
plt.figure(figsize=(7,5))
reason_counts = df['churn_reason'].value_counts()

bars = plt.bar(reason_counts.index, reason_counts.values, color=['#f5b041','#5dade2','#48c9b0','#a569bd'])
plt.title("Distribution of Seller Churn Reasons", fontsize=14, weight='bold')
plt.xlabel("Churn Reason")
plt.ylabel("Number of Sellers")
plt.xticks(rotation=15)
plt.grid(axis='y', linestyle='--', alpha=0.7)

for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height + 10, f'{int(height)}',
             ha='center', va='bottom', fontsize=10, weight='bold')

plt.tight_layout()
plt.show()

# ======================================================
# 3️⃣ VISUAL 2: CORRELATION HEATMAP BETWEEN MODEL PROBABILITIES
# ======================================================
model_cols = ['churn_prob_RF','churn_prob_XGB','churn_prob_TabPFN']
corr = df[model_cols].corr()

plt.figure(figsize=(6,5))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.8)
plt.title("Correlation Between Model Churn Probabilities", fontsize=14, weight='bold')
plt.tight_layout()
plt.show()

# ======================================================
# 4️⃣ SUMMARY STATS
# ======================================================
print("\n📈 Average Churn Probability by Model:")
for col in model_cols:
    print(f"{col}: {df[col].mean():.3f}")

print("\n✅ Visualizations completed successfully!")
