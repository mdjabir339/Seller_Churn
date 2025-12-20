# ======================================================
# 📊 MODEL PERFORMANCE COMPARISON CHART (FINAL VERSION)
# ======================================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# 1️⃣ Load your saved model comparison results
# Change the path below if needed
df = pd.read_csv(r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn\model_comparison_results_xgb.csv")

# 2️⃣ Clean and ensure all metric columns are numeric
metric_cols = ['Accuracy', 'F1', 'ROC-AUC', 'MCC']
for col in metric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# 3️⃣ Reshape data for plotting
df_melt = df.melt(id_vars="Model", var_name="Metric", value_name="Score")

# 4️⃣ Configure Seaborn style
sns.set(style="whitegrid", font_scale=1.1)
plt.figure(figsize=(10, 6))

# 5️⃣ Create grouped bar plot
palette = sns.color_palette("coolwarm", n_colors=df['Model'].nunique())

sns.barplot(
    data=df_melt,
    x="Metric",
    y="Score",
    hue="Model",
    palette=palette
)

# 6️⃣ Customize labels, limits, and layout
plt.title("Model Performance Comparison (Behavioral vs +PV, PU, SAT)", fontsize=14, pad=20)
plt.xlabel("Performance Metric", fontsize=12)
plt.ylabel("Score", fontsize=12)
plt.ylim(0.6, 0.9)  # Adjust range for clarity
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Model")
plt.tight_layout()

# 7️⃣ Save and show the chart
plt.savefig("model_comparison_chart_final.png", dpi=300, bbox_inches="tight")
plt.show()

print("\n✅ Chart created and saved as: model_comparison_chart_final.png")
