import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target  # 0=malignant, 1=benign
print(f"Samples: {len(X)}, features: {X.shape[1]}")
print("Class counts (0=malignant, 1=benign):", y.value_counts().to_dict())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=5000, random_state=42)),
    "Support Vector Machine": make_pipeline(
        StandardScaler(), SVC(probability=True, random_state=42)),
    "Random Forest": RandomForestClassifier(
        n_estimators=400, random_state=42, class_weight="balanced"),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
for name, model in models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, pred)
    # malignant recall = correctly caught malignant / all malignant
    mal_recall = cm[0, 0] / cm[0].sum()
    results[name] = {
        "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
        "cv_roc_auc_std": round(float(cv_scores.std()), 4),
        "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "malignant_recall": round(float(mal_recall), 4),
        "confusion_matrix": cm.tolist(),
    }
    print(f"\n{name}: {results[name]}")
    print(classification_report(y_test, pred, target_names=data.target_names))

best_name = max(results, key=lambda n: results[n]["test_roc_auc"])
best = models[best_name]
print(f"\nBest model by test ROC-AUC: {best_name}")

# Confusion matrix plot
cm = confusion_matrix(y_test, best.predict(X_test))
fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1], labels=["Predicted\nmalignant", "Predicted\nbenign"])
ax.set_yticks([0, 1], labels=["Actual\nmalignant", "Actual\nbenign"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_title(f"Confusion Matrix — {best_name}")
fig.tight_layout(); fig.savefig("results/confusion_matrix.png", dpi=200); plt.close(fig)

# ROC curve plot (all models)
fig, ax = plt.subplots(figsize=(6, 5))
for name, model in models.items():
    proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
ax.plot([0, 1], [0, 1], "--", color="grey")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — Breast Cancer Wisconsin"); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig("results/roc_curve.png", dpi=200); plt.close(fig)

# Feature importance (Random Forest)
rf = models["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7, 5))
imp.head(10).iloc[::-1].plot.barh(ax=ax, color="#c2185b")
ax.set_title("Top 10 Features — Random Forest"); ax.set_xlabel("Importance")
fig.tight_layout(); fig.savefig("results/feature_importance.png", dpi=200); plt.close(fig)

with open("results/metrics.json", "w") as f:
    json.dump({"best_model": best_name, "results": results}, f, indent=2)
print("\nSaved: results/confusion_matrix.png, roc_curve.png, feature_importance.png, metrics.json")
