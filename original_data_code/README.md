# Seller Churn Prediction Pipeline

This repository contains the full experimental pipeline used for seller churn prediction and churn reason generation.  
The workflow reflects a **realistic, iterative research process**, including exploratory analysis, model refinement, and final result generation.

---

## Data Availability

- **Source dataset (Brazilian E-Commerce / Olist):**  
  Kaggle: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

- **Original seller dataset (processed from Olist):**  
  Google Drive: https://drive.google.com/drive/folders/15XQg8GPcsiD5c4Ntu8nrbjxVvVm6pRt7?usp=sharing

- **Main data folder (all datasets):**  
  Google Drive: https://drive.google.com/drive/folders/1mXF0FGAoMBV12Te48n_W9sm4Qq0GWzGz?usp=sharing

---

## Repository Contents

The repository consists of the following scripts:

- `build_features.py`
- `train_models.py`
- `feature_importance_analysis.py`
- `predict_churn_with_reason.py`
- `all_models_predict_churn_with_reason.py`
- `train_new_model_comparison.py`
- `plot_model_comparison.py`
- `visualize_all_models_results.py`

Generated CSV files and figures are stored in the same directory for transparency.

---

## Actual Execution Workflow (Based on File Timestamps)

The scripts were not executed strictly in a single linear order.  
Some plots were generated earlier during exploratory analysis, which explains why certain figures appear before later modelling steps in the file timestamps.

### Step 1: Feature Engineering
- Script: `build_features.py`
- Output: `seller_features.csv`

This step aggregates raw seller data into seller-level behavioural features and constructs perception-based variables such as Perceived Value (PV), Platform Usability (PU), and Satisfaction (SAT).  
All later steps depend on this dataset.

---

### Step 2: Initial Model Training
- Script: `train_models.py`

Baseline models (Random Forest, XGBoost, TabPFN) were trained using the engineered features.

---

### Step 3: Exploratory Model Comparison (Early Plotting)
- Script: `plot_model_comparison.py`
- Output: `model_comparison_chart_final.png`

Initial plots were created to compare model performance during early exploratory analysis.  
These plots guided further modelling decisions and therefore appear earlier in the timeline.

---

### Step 4: Feature Importance Analysis
- Script: `feature_importance_analysis.py`
- Output: `feature_importance_comparison.png`

Feature importance scores were computed to support interpretability and enable churn reason generation.

---

### Step 5: Churn Prediction with Reason Assignment
- Script: `predict_churn_with_reason.py`
- Output: `seller_features_with_churn_reason.csv`

This step predicts churn probability and assigns human-readable churn reasons using feature importance patterns.

---

### Step 6: Extended Model Comparison
- Script: `train_new_model_comparison.py`
- Output: `new_model_comparison_results.csv`

An updated comparison of models was conducted using refined configurations and metrics.

---

### Step 7: Churn Prediction for All Models (Final Dataset)
- Script: `all_models_predict_churn_with_reason.py`
- Output: `all_models_seller_features_with_churn_reason.csv`

This file represents the **final dataset** used for analysis and discussion in the thesis.

---

### Step 8: Final Visualisation
- Script: `visualize_all_models_results.py`
- Outputs:
  - `visualize_all_models_results.png`
  - `visualize_all_models_results_2.png`

These figures summarise churn probabilities and churn reasons across all models.

---
