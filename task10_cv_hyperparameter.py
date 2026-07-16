"""
PKCERT AI & Software Development Internship
Task 10 - Cross-Validation & Hyperparameter Tuning
Dataset: Breast Cancer Wisconsin (Diagnostic) Dataset - sklearn built-in
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score,
    GridSearchCV, RandomizedSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

RANDOM_STATE = 42

# ----------------------------------------------------------------------
# PART A - DATASET PREPARATION
# ----------------------------------------------------------------------
print("="*70)
print("PART A - DATASET PREPARATION")
print("="*70)

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

print(f"Dataset shape: {X.shape}")
print(f"Number of features: {X.shape[1]}")
print(f"Target classes: {dict(zip(data.target_names, [0,1]))}")
print(f"Class distribution:\n{y.value_counts()}")
print(f"\nFirst 5 rows:\n{X.head()}")
print(f"\nMissing values in dataset: {X.isnull().sum().sum()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# ----------------------------------------------------------------------
# PART B - CROSS VALIDATION (Baseline model)
# ----------------------------------------------------------------------
print("\n" + "="*70)
print("PART B - CROSS-VALIDATION")
print("="*70)

baseline_model = SVC(kernel="rbf", random_state=RANDOM_STATE)

cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = cross_val_score(baseline_model, X_train_scaled, y_train,
                             cv=cv_strategy, scoring="accuracy")

print(f"5-Fold CV Accuracy scores: {np.round(cv_scores, 4)}")
print(f"Mean CV Accuracy: {cv_scores.mean():.4f}")
print(f"Standard Deviation: {cv_scores.std():.4f}")

baseline_model.fit(X_train_scaled, y_train)
y_pred_baseline = baseline_model.predict(X_test_scaled)

baseline_acc = accuracy_score(y_test, y_pred_baseline)
baseline_prec = precision_score(y_test, y_pred_baseline)
baseline_rec = recall_score(y_test, y_pred_baseline)
baseline_f1 = f1_score(y_test, y_pred_baseline)
baseline_cm = confusion_matrix(y_test, y_pred_baseline)

print(f"\nBaseline Model (default SVC hyperparameters) - Test Set Performance:")
print(f"Accuracy : {baseline_acc:.4f}")
print(f"Precision: {baseline_prec:.4f}")
print(f"Recall   : {baseline_rec:.4f}")
print(f"F1-Score : {baseline_f1:.4f}")
print(f"Confusion Matrix:\n{baseline_cm}")

# ----------------------------------------------------------------------
# PART C - HYPERPARAMETER TUNING
# ----------------------------------------------------------------------
print("\n" + "="*70)
print("PART C - HYPERPARAMETER TUNING")
print("="*70)

param_grid = {
    "C": [0.1, 1, 10, 100],
    "gamma": ["scale", 0.01, 0.001, 0.0001],
    "kernel": ["rbf", "linear"]
}

print("\n--- GridSearchCV ---")
grid_search = GridSearchCV(
    estimator=SVC(random_state=RANDOM_STATE),
    param_grid=param_grid,
    cv=cv_strategy,
    scoring="accuracy",
    n_jobs=-1
)
grid_search.fit(X_train_scaled, y_train)

print(f"Best parameters (GridSearchCV): {grid_search.best_params_}")
print(f"Best CV accuracy (GridSearchCV): {grid_search.best_score_:.4f}")

y_pred_grid = grid_search.best_estimator_.predict(X_test_scaled)
grid_acc = accuracy_score(y_test, y_pred_grid)
grid_prec = precision_score(y_test, y_pred_grid)
grid_rec = recall_score(y_test, y_pred_grid)
grid_f1 = f1_score(y_test, y_pred_grid)
grid_cm = confusion_matrix(y_test, y_pred_grid)

print(f"\nGridSearchCV Tuned Model - Test Set Performance:")
print(f"Accuracy : {grid_acc:.4f}")
print(f"Precision: {grid_prec:.4f}")
print(f"Recall   : {grid_rec:.4f}")
print(f"F1-Score : {grid_f1:.4f}")
print(f"Confusion Matrix:\n{grid_cm}")

print("\n--- RandomizedSearchCV ---")
param_dist = {
    "C": np.logspace(-2, 2, 20),
    "gamma": np.logspace(-4, 0, 20),
    "kernel": ["rbf", "linear"]
}

random_search = RandomizedSearchCV(
    estimator=SVC(random_state=RANDOM_STATE),
    param_distributions=param_dist,
    n_iter=20,
    cv=cv_strategy,
    scoring="accuracy",
    random_state=RANDOM_STATE,
    n_jobs=-1
)
random_search.fit(X_train_scaled, y_train)

print(f"Best parameters (RandomizedSearchCV): {random_search.best_params_}")
print(f"Best CV accuracy (RandomizedSearchCV): {random_search.best_score_:.4f}")

y_pred_random = random_search.best_estimator_.predict(X_test_scaled)
random_acc = accuracy_score(y_test, y_pred_random)
random_prec = precision_score(y_test, y_pred_random)
random_rec = recall_score(y_test, y_pred_random)
random_f1 = f1_score(y_test, y_pred_random)
random_cm = confusion_matrix(y_test, y_pred_random)

print(f"\nRandomizedSearchCV Tuned Model - Test Set Performance:")
print(f"Accuracy : {random_acc:.4f}")
print(f"Precision: {random_prec:.4f}")
print(f"Recall   : {random_rec:.4f}")
print(f"F1-Score : {random_f1:.4f}")
print(f"Confusion Matrix:\n{random_cm}")

# ----------------------------------------------------------------------
# PART D - COMPARATIVE ANALYSIS
# ----------------------------------------------------------------------
print("\n" + "="*70)
print("PART D - COMPARATIVE ANALYSIS")
print("="*70)

comparison = pd.DataFrame({
    "Model": ["Baseline SVC", "GridSearchCV Tuned", "RandomizedSearchCV Tuned"],
    "Accuracy": [baseline_acc, grid_acc, random_acc],
    "Precision": [baseline_prec, grid_prec, random_prec],
    "Recall": [baseline_rec, grid_rec, random_rec],
    "F1-Score": [baseline_f1, grid_f1, random_f1]
})
print(comparison.to_string(index=False))

comparison.to_csv("model_comparison_results.csv", index=False)
print("\nSaved comparison table to model_comparison_results.csv")

# ----------------------------------------------------------------------
# VISUALIZATIONS
# ----------------------------------------------------------------------

plt.figure(figsize=(8, 5))
plt.plot(range(1, 6), cv_scores, marker="o", linestyle="--", color="royalblue")
plt.axhline(cv_scores.mean(), color="red", linestyle=":", label=f"Mean = {cv_scores.mean():.4f}")
plt.title("5-Fold Cross-Validation Accuracy (Baseline SVC)")
plt.xlabel("Fold Number")
plt.ylabel("Accuracy")
plt.xticks(range(1, 6))
plt.legend()
plt.tight_layout()
plt.savefig("cv_fold_scores.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, cm, title in zip(
    axes,
    [baseline_cm, grid_cm, random_cm],
    ["Baseline SVC", "GridSearchCV Tuned", "RandomizedSearchCV Tuned"]
):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=data.target_names, yticklabels=data.target_names)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.close()

comparison_melted = comparison.melt(id_vars="Model", var_name="Metric", value_name="Score")
plt.figure(figsize=(10, 6))
sns.barplot(data=comparison_melted, x="Metric", y="Score", hue="Model")
plt.title("Baseline vs GridSearchCV vs RandomizedSearchCV - Performance Comparison")
plt.ylim(0.85, 1.02)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("model_comparison_chart.png", dpi=150)
plt.close()

print("\nAll visualizations saved: cv_fold_scores.png, confusion_matrices.png, model_comparison_chart.png")
print("\nScript execution completed successfully.")
