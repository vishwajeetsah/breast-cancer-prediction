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

## Global research survey — who is working on this
- **Google Health / DeepMind + Imperial College London + Northwestern (Nature, 2020):** AI trained on ~91,000 mammograms (US + UK) reduced false positives by 5.7%/1.2% and false negatives by 9.4%/2.7% (US/UK) vs clinical practice, and beat all six radiologists in a reader study. Lesson: large, representative, multi-country data + reader studies, not one dataset.
- **Google Research + NHS (Nature Cancer, 2026):** mammography AI v1.2 on 115,973 NHS mammograms raised cancer detection from 7.54 to 9.33 per 1,000 women and caught 25% of interval cancers; prospective deployment needed threshold recalibration. Lesson: fairness checks and recalibration after deployment are mandatory.
- **AIIMS Delhi + C-DAC Pune — iOncology.ai (2024):** indigenous AI platform for early detection of breast and ovarian cancer, ~5 lakh radiological/histopathological images, deployed for validation in five district hospitals. Lesson: Indian data, Indian deployment context.
- **AIIMS Delhi mammography AI (2026):** second-reader model trained completely on Indian data, tested on 3,000–4,000 patients, 99% negative predictive value at study threshold; technology transferred to BPL Technologies for regulatory approval and deployment. Lesson: the goal is a safety net for radiologists, especially where specialists are scarce — not replacing doctors.
- **AIIMS + IIT Delhi Centre of Excellence (₹300 crore):** AI for breast/oral/cervical cancer screening, chronic disease, blindness, AMR and maternal health, with ICMR–IISc–AIIMS MIDAS national dataset project. Lesson: quality-graded national datasets are India's bottleneck.

## What this project adopts from that research
1. False-negative-first evaluation (malignant recall) — same priority as AIIMS second-reader design
2. Honest validation: cross-validation + held-out test, no leakage
3. Clear limits: learning model, not a diagnostic tool; clinical use needs Indian data, prospective validation, fairness audit and regulatory approval
