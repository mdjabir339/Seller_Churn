import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("seller_features_1m_v5_with_tabpfn_full_features.csv")

ORDER = [
    "Likely to Stay",
    "Low Perceived Value",
    "Low Satisfaction",
    "Low Platform Usability"
]

COLORS = {
    "Likely to Stay": "#F5B041",          # orange
    "Low Perceived Value": "#5DADE2",     # blue
    "Low Satisfaction": "#48C9B0",         # green
    "Low Platform Usability": "#2C3E50",   # dark grey
}

# enforce consistent order
df["churn_reason"] = pd.Categorical(
    df["churn_reason"], categories=ORDER, ordered=True
)

counts = df["churn_reason"].value_counts().reindex(ORDER)

plt.figure(figsize=(11,6))

bars = plt.bar(
    counts.index,
    counts.values,
    color=[COLORS[c] for c in counts.index]
)

plt.title("Churn Reason Distribution (1M Sellers)", fontsize=14)
plt.xlabel("Churn Reason")
plt.ylabel("Count")
plt.xticks(rotation=20)

# value labels
for bar in bars:
    h = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        h,
        f"{int(h):,}",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold"
    )

plt.tight_layout()

# --- 300 DPI export for LaTeX ---
plt.savefig("churn_reason_distribution_1m.png", dpi=300, bbox_inches="tight")
plt.show()
