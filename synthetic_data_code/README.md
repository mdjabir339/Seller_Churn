# Seller Churn Prediction Pipeline (1M Sellers)

This repository contains the full experimental pipeline used for **large-scale seller churn prediction and churn reason generation** on a synthetic dataset of **1,000,000 sellers**.  
The workflow reflects a **realistic, iterative research process**, including synthetic data construction, teacher–student modelling, large-scale model evaluation, capability analysis, and final churn reason assignment.

The synthetic dataset was generated using custom Python code during the data preparation phase. The exact code is not a single standalone script but part of the data engineering workflow that produced Final_seller_features_1m_realistic_v5.csv

---

## Data Availability

- **Source dataset (Brazilian E-Commerce / Olist):**  
  Kaggle: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

- **1M seller dataset (processed from Olist):**  
  Google Drive: https://drive.google.com/drive/folders/1904TJL_M9A_Luer8KMpEy8ma5hqpIJCL?usp=sharing

- **Main data folder (all datasets):**  
  Google Drive: https://drive.google.com/drive/folders/1mXF0FGAoMBV12Te48n_W9sm4Qq0GWzGz?usp=sharing

---

## Repository Contents

The repository consists of the following scripts and files:

- `Final_teacher_tabpfn.py`
- `all_model_Final_train_1M.py`
- `Capability_Graphs_RF.py`
- `1M_churn_reasons.py`
- `churn_reason_distribution_graph.py`

Generated CSV files and figures are stored in the same directory for transparency and reproducibility.

---

## Actual Execution Workflow (Based on File Timestamps)

The scripts were **not executed strictly in a single linear order**.  
Some figures were generated earlier during exploratory analysis, which explains why certain plots may appear before later modelling steps in the file timestamps.

The workflow below reflects the **logical execution order used in the thesis**.

---

### Step 1: Synthetic Dataset Construction (1M Sellers)

- **Output dataset:**  
  `Final_seller_features_1m_realistic_v5.csv`

A synthetic dataset containing **1,000,000 sellers** was created using statistical sampling and generative techniques based on the original Olist seller-level distributions.  
The dataset includes:

- Behavioural features (GMV, buyers, delivery performance, cancellations, tenure)
- Psychological constructs:
  - Perceived Value (PV)
  - Platform Usability (PU)
  - Satisfaction (SAT)

This dataset serves as the foundation for all large-scale experiments.

---

### Step 2: Teacher Model Training (TabPFN)

- **Script:** `Final_teacher_tabpfn.py`
- **Input:** `Final_seller_features_1m_realistic_v5.csv`
- **Output:** `Final_seller_features_1m_realistic_v5_with_tabpfn.csv`

In this step, **TabPFN** is trained as a **teacher model** using behavioural and perception-based features.  
The model generates a teacher-level churn probability for each seller, which is later used in teacher–student experiments.

---

### Step 3: Large-Scale Model Training and Evaluation

- **Script:** `all_model_Final_train_1M.py`
- **Input:** `Final_seller_features_1m_realistic_v5_with_tabpfn.csv`

Multiple models were trained and evaluated at scale, including:

- Logistic Regression  
- Random Forest  
- XGBoost  

Each model was tested under different feature configurations:
- Behavioural only  
- Behavioural + PV, PU, SAT  
- Full feature set + teacher probability  

Performance metrics (Accuracy, F1-score, ROC-AUC, MCC, runtime) were computed and reported in the thesis.

---

### Step 4: Model Capability Analysis (Random Forest)

- **Script:** `Capability_Graphs_RF.py`
- **Outputs:**
  - `roc_curve_rf.png`
  - `pr_curve_rf.png`
  - `calibration_curve_rf.png`

Random Forest was selected as a **representative student model** due to its strong and stable performance at large scale.  
Capability analysis evaluates:

- Discrimination ability (ROC)
- Minority-class performance (Precision–Recall)
- Probability reliability (Calibration)

---

### Step 5: Churn Probability and Reason Assignment

- **Script:** `1M_churn_reasons.py`
- **Model used:** Random Forest (+PV, PU, SAT)

This step generates seller-level churn probabilities and assigns **interpretable churn reasons**.  
Random Forest with perception-based features was chosen because it achieved higher and more stable performance, although the framework allows replacing the model if desired.

**Method:**
- If predicted churn probability < 0.5 → *Likely to Stay*
- Otherwise → churn reason is determined by the weakest psychological construct (PV, PU, or SAT), using z-score normalisation

- **Output dataset:**  
  `Final_seller_features_1m_realistic_v5_with_rf_probs_and_reasons_zscore.csv`

---

### Step 6: Churn Reason Distribution Visualisation

- **Script:** `churn_reason_distribution_graph.py`
- **Input:**  
  `Final_seller_features_1m_realistic_v5_with_rf_probs_and_reasons_zscore.csv`
- **Output figure:**  
  `churn_reason_distribution_rf_zscore.png`

This figure shows the final distribution of churn reasons across **1,000,000 sellers**, including:
- Likely to Stay
- Low Perceived Value
- Low Platform Usability
- Low Satisfaction

---

## Notes

- All experiments were conducted as part of an academic research workflow.
- Generated CSV files and figures are retained for reproducibility.
- The pipeline is modular and can be adapted to alternative models or datasets.

---

## License

This repository is intended for **academic and research use only**.
