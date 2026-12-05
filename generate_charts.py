import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import shap

# Set plot font to standard thesis formatting
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 12

print("Generating synthetic Lassa fever dataset for evaluation charts...")

# --- 1. Load or Generate Dataset ---
# If you have your dataset CSV file, uncomment the line below and update the path:
# df = pd.read_csv("lassa_fever_dataset.csv")

# Synthetic data fallback matching your system features (1000 records)
np.random.seed(42)
n_samples = 1000

features = {
    'fever_duration': np.random.randint(1, 15, size=n_samples),
    'rodent_exposure': np.random.choice([0, 1], size=n_samples, p=[0.6, 0.4]),
    'sore_throat': np.random.choice([0, 1], size=n_samples, p=[0.5, 0.5]),
    'mucosal_bleeding': np.random.choice([0, 1], size=n_samples, p=[0.8, 0.2]),
    'headache': np.random.choice([0, 1], size=n_samples, p=[0.3, 0.7]),
    'abdominal_pain': np.random.choice([0, 1], size=n_samples, p=[0.5, 0.5]),
    'vomiting': np.random.choice([0, 1], size=n_samples, p=[0.6, 0.4]),
    'contact_with_patient': np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])
}

X = pd.DataFrame(features)

# Target generation logic aligning with clinical weights
risk_score = (
    X['fever_duration'] * 0.25 +
    X['rodent_exposure'] * 2.5 +
    X['mucosal_bleeding'] * 3.0 +
    X['sore_throat'] * 1.5 +
    X['contact_with_patient'] * 2.0 +
    np.random.normal(0, 1, size=n_samples)
)
y = (risk_score > 4.5).astype(int)

# --- 2. Train-Test Split (80% Train, 20% Held-Out Test) ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

print("Training Random Forest and XGBoost models...")

# --- 3. Fit Models ---
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

xgb_model = xgb.XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42, eval_metric='logloss')
xgb_model.fit(X_train, y_train)


# --- 4. Generate Figure 4.11: Confusion Matrix Comparison ---
print("Rendering Figure 4.11 (Confusion Matrix)...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

rf_preds = rf_model.predict(X_test)
rf_cm = confusion_matrix(y_test, rf_preds)
disp_rf = ConfusionMatrixDisplay(confusion_matrix=rf_cm, display_labels=["Low Risk", "High Risk"])
disp_rf.plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("Random Forest Confusion Matrix", fontsize=13, fontweight="bold")

xgb_preds = xgb_model.predict(X_test)
xgb_cm = confusion_matrix(y_test, xgb_preds)
disp_xgb = ConfusionMatrixDisplay(confusion_matrix=xgb_cm, display_labels=["Low Risk", "High Risk"])
disp_xgb.plot(ax=axes[1], cmap="Greens", colorbar=False)
axes[1].set_title("XGBoost Confusion Matrix", fontsize=13, fontweight="bold")

plt.tight_layout()
plt.savefig("figure_4_11_confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()


# --- 5. Generate Figure 4.12: ROC-AUC Performance Curves ---
print("Rendering Figure 4.12 (ROC-AUC Curves)...")
plt.figure(figsize=(8, 6))

rf_probs = rf_model.predict_proba(X_test)[:, 1]
xgb_probs = xgb_model.predict_proba(X_test)[:, 1]

fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_probs)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_probs)

auc_rf = auc(fpr_rf, tpr_rf)
auc_xgb = auc(fpr_xgb, tpr_xgb)

plt.plot(fpr_xgb, tpr_xgb, color="#2b5c8f", lw=2.5, label=f"XGBoost (AUC = {auc_xgb:.3f})")
plt.plot(fpr_rf, tpr_rf, color="#d95f02", lw=2, linestyle="--", label=f"Random Forest (AUC = {auc_rf:.3f})")
plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle=":")

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
plt.ylabel("True Positive Rate (Sensitivity)", fontsize=12)
plt.title("ROC-AUC Curve Comparison", fontsize=13, fontweight="bold")
plt.legend(loc="lower right", frameon=True)
plt.grid(alpha=0.3)

plt.savefig("figure_4_12_roc_auc_curve.png", dpi=300, bbox_inches="tight")
plt.close()


# --- 6. Generate Figure 4.13: Global TreeSHAP Feature Importance ---
print("Rendering Figure 4.13 (SHAP Summary Plot)...")
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer(X_test)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.title("TreeSHAP Global Feature Importance", fontsize=13, fontweight="bold")
plt.xlabel("Mean |SHAP Value| (Impact on Model Output)", fontsize=12)

plt.savefig("figure_4_13_shap_summary.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nSuccess! All three figure files have been generated and saved:")
print("1. figure_4_11_confusion_matrix.png")
print("2. figure_4_12_roc_auc_curve.png")
print("3. figure_4_13_shap_summary.png")