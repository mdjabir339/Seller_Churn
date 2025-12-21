# Seller Churn Prediction

This repository contains the full implementation and experimental code developed for the Master’s thesis **“Churn Prediction for Sellers”**, submitted to the Faculty of Mathematics and Informatics, Vilnius University.

The project focuses on predicting seller churn in online marketplaces by combining behavioural data with theory-driven psychological constructs and a scalable teacher–student machine learning framework.

---

## Data Availability

Due to size and privacy constraints, the datasets used in this study are not hosted directly in this repository. All data required to reproduce the experiments is available via the links below.

- **Source dataset (Brazilian E-Commerce / Olist):**  
  Kaggle: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

- **Original seller dataset (processed from Olist):**  
  Google Drive: https://drive.google.com/drive/folders/15XQg8GPcsiD5c4Ntu8nrbjxVvVm6pRt7?usp=sharing

- **Synthetic large-scale dataset (1M sellers):**  
  Google Drive: https://drive.google.com/drive/folders/1904TJL_M9A_Luer8KMpEy8ma5hqpIJCL?usp=sharing

- **Main data folder (all datasets):**  
  Google Drive: https://drive.google.com/drive/folders/1mXF0FGAoMBV12Te48n_W9sm4Qq0GWzGz?usp=sharing

The provided scripts can be executed after downloading the datasets and placing them in the appropriate local paths as described in the code.  
All data usage follows the original dataset’s licensing terms and is intended solely for academic research.

---

## Overview

Online marketplaces depend on third-party sellers, and seller churn can negatively affect platform revenue, variety, and buyer satisfaction. Traditional churn models mostly depend on behavioural signals and often fail to explain *why* sellers will leave.

This work addresses that gap by:
- incorporating psychological constructs derived from established theories,
- improving interpretability alongside predictive accuracy,
- and evaluating scalability on a large synthetic seller population.

---

## Key Features

This project uses a structured feature engineering pipeline to derive seller-level behavioural metrics from transactional, logistics, and review data. These behavioural signals are complemented by theory-driven psychological constructs that capture sellers’ perceived value (PV), platform usability (PU), and overall satisfaction (SAT).

- **Machine Learning Models**
  - Logistic Regression (baseline)
  - Random Forest
  - XGBoost
  - TabPFN (teacher model)

- **Teacher–Student Framework**  
  TabPFN is used as a potential teacher model, Random Forest and XGBoost act as scalable student models trained with teacher probabilities.

- **Churn Reason Assignment**  
  Interpretable labels (e.g., *Low PV*, *Low PU*, *Low SAT*) derived from predicted churn risk and construct scores.

---
## Dataset

- **Primary Dataset:** Brazilian E-Commerce Public Dataset (Olist)
- **Scope:** Seller-level churn prediction
