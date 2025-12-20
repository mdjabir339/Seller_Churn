# Seller Churn Prediction

This repository contains the full implementation and experimental code developed for the Master’s thesis **“Churn Prediction for Sellers”**, submitted to the Faculty of Mathematics and Informatics, Vilnius University.

The project focuses on predicting seller churn in online marketplaces by combining behavioural data with theory-driven psychological constructs and a scalable teacher–student machine learning framework.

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
