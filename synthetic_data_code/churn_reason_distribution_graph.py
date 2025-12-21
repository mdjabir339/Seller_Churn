import pandas as pd
import matplotlib.pyplot as plt

# Load final z-score based dataset
df = pd.read_csv(
    "Final_seller_features_1m_realistic_v5_with_rf_probs_and_reasons_zscore.csv"
)

# Fixed order
reason_order = [
    "Likely to Stay",
    "Low Perceived Value",
    "Low Platform Usability",
    "Low Satisfaction",
]

counts = df["rf_churn_reason"].value_counts().reindex(reason_order, fill_value=0)

# Exact color palette (matches your reference)
colors = [
    "#4C4E8A",  # Likely to Stay (blue-purple)
    "#2F6F7E",  # Low Perceived Value (teal)
    "#2E8B57",  # Low Platform Usability (green)
    "#8BC34A",  # Low Satisfaction (light green)
]

# Plot
plt.figure(figsize=(7,4))
bars = plt.bar(counts.index, counts.values, color=colors)

plt.title("Churn Reason Distribution (1,000,000 Sellers)")
plt.xlabel("Churn Reason")
plt.ylabel("Count")
plt.xticks(rotation=20)

# Value labels on top
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{int(height):,}",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold"
    )

plt.tight_layout()

# Save for Overleaf
plt.savefig(
    "churn_reason_distribution_rf_zscore.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
