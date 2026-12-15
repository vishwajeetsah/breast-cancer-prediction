# Breast Cancer Prediction — Machine Learning on Medical Data

**Author:** Vishwajeet Sah · B.A. LL.B. (Hons), Dr. Harisingh Gour Vishwavidyalaya, Sagar
**Series:** Medical ML Projects (1 of 5) · Law is my primary field; machine learning is my supplementary skill for evidence-based, data-driven work.

## Problem
Classify a breast tumour as **malignant** or **benign** from 30 numeric measurements of cell nuclei in a digitised fine-needle aspirate (FNA) image. In this task, the costly error is a **false negative** — calling a malignant tumour benign — so malignant recall matters more than raw accuracy.

## Dataset
- **Breast Cancer Wisconsin (Diagnostic)** — UCI Machine Learning Repository, dataset 17 (CC BY 4.0)
- 569 samples · 30 features · 212 malignant / 357 benign
- Loaded directly from scikit-learn (`load_breast_cancer`), no manual download needed
- Source: Wolberg, Street & Mangasarian, University of Wisconsin

## Method
1. Stratified 80/20 train–test split (`random_state=42`) so both sets keep the class ratio
2. Feature scaling inside a pipeline (no leakage from test data)
3. Three models compared: Logistic Regression, Support Vector Machine, Random Forest
4. 5-fold stratified cross-validation on the training set (ROC-AUC)
5. Final evaluation on the held-out test set: accuracy, ROC-AUC, malignant recall, confusion matrix

## Results (held-out test set, 114 samples)

| Model | CV ROC-AUC | Test Accuracy | Test ROC-AUC | Malignant Recall |
|---|---|---|---|---|
| **Logistic Regression** | **0.9959 ± 0.0050** | **98.25%** | **0.9954** | **97.62%** |
| Support Vector Machine | 0.9956 ± 0.0048 | 98.25% | 0.9950 | 97.62% |
| Random Forest | 0.9916 ± 0.0058 | 93.86% | 0.9937 | 92.86% |

Best model: **Logistic Regression** — it missed only 1 of 42 malignant cases in the test set.

![Confusion Matrix](results/confusion_matrix.png)
![ROC Curve](results/roc_curve.png)
![Feature Importance](results/feature_importance.png)

## Key learning
- Simple, well-scaled linear models can beat ensembles on clean tabular medical data
- Evaluation must match clinical cost: recall for the malignant class first, accuracy second
- Pipelines prevent data leakage; cross-validation gives a more honest score than one split

## Run it
```bash
pip install -r requirements.txt
python train.py
```
Outputs are saved to `results/` (confusion matrix, ROC curve, feature importance, `metrics.json`).

## Limitations & ethics
- Learning project only. This model is **not a medical tool** and cannot diagnose anyone.
- Single dataset, single institution, 1990s data — no external or clinical validation.
- Real deployment would need prospective validation, calibration, bias audit across patient groups, and regulatory approval.

## Next in series
2. Heart Disease Prediction · 3. Pneumonia Detection (Chest X-Ray) · 4. Skin Cancer Classification · 5. Diabetic Retinopathy Grading
