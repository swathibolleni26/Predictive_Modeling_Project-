"""
================================================================================
PREDICTIVE MODELING USING MACHINE LEARNING - FIXED VERSION
================================================================================
Fixed issues:
- All graphs now save to files (no display needed)
- All 4 parts print completely
- No matplotlib backend issues
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, r2_score, mean_absolute_error,
    confusion_matrix, classification_report, roc_curve, roc_auc_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_regression, make_classification
import warnings
import os

# Suppress warnings
warnings.filterwarnings('ignore')

# Set random seed
np.random.seed(42)

# Create output directories
if not os.path.exists('output'):
    os.makedirs('output')
if not os.path.exists('output/visualizations'):
    os.makedirs('output/visualizations')

# Use non-interactive backend
plt.ioff()

print("=" * 80)
print("🎯 PREDICTIVE MODELING USING MACHINE LEARNING")
print("=" * 80)
print("\nKey Features:")
print("  ✓ Linear Regression for regression problems")
print("  ✓ Decision Tree & Random Forest for classification problems")
print("  ✓ Model training and testing for accuracy")
print("  ✓ Confusion matrices and ROC curves for visualization")
print("=" * 80)

# =============================================================================
# PART 1: LINEAR REGRESSION
# =============================================================================
print("\n" + "=" * 80)
print("📈 PART 1: LINEAR REGRESSION - Regression Problem")
print("=" * 80)

print("\n📊 Generating synthetic regression dataset...")
X_reg, y_reg = make_regression(n_samples=1000, n_features=10, 
                                random_state=42, noise=10)

print(f"   Dataset size: {X_reg.shape[0]} samples, {X_reg.shape[1]} features")

X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

print(f"   Training set: {X_reg_train.shape[0]} samples")
print(f"   Testing set: {X_reg_test.shape[0]} samples")

scaler_reg = StandardScaler()
X_reg_train_scaled = scaler_reg.fit_transform(X_reg_train)
X_reg_test_scaled = scaler_reg.transform(X_reg_test)

print("\n🔧 Training Linear Regression model...")
lin_reg = LinearRegression()
lin_reg.fit(X_reg_train_scaled, y_reg_train)

y_reg_pred = lin_reg.predict(X_reg_test_scaled)

mse = mean_squared_error(y_reg_test, y_reg_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_reg_test, y_reg_pred)
r2 = r2_score(y_reg_test, y_reg_pred)

print(f"\n✅ Linear Regression Model Results:")
print(f"   • Mean Squared Error (MSE):      {mse:.4f}")
print(f"   • Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"   • Mean Absolute Error (MAE):     {mae:.4f}")
print(f"   • R-squared (R2) Score:          {r2:.4f}")
print(f"   • Model Accuracy:                {r2*100:.2f}%")

# =============================================================================
# PART 2: DECISION TREE CLASSIFIER
# =============================================================================
print("\n" + "=" * 80)
print("🌳 PART 2: DECISION TREE CLASSIFIER - Classification Problem")
print("=" * 80)

print("\n📊 Generating synthetic classification dataset...")
X_clf, y_clf = make_classification(n_samples=1000, n_features=10,
                                    n_informative=8, n_classes=2,
                                    random_state=42)

print(f"   Dataset size: {X_clf.shape[0]} samples, {X_clf.shape[1]} features")

X_clf_train, X_clf_test, y_clf_train, y_clf_test = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42
)

print(f"   Training set: {X_clf_train.shape[0]} samples")
print(f"   Testing set: {X_clf_test.shape[0]} samples")

scaler_clf = StandardScaler()
X_clf_train_scaled = scaler_clf.fit_transform(X_clf_train)
X_clf_test_scaled = scaler_clf.transform(X_clf_test)

print("\n🔧 Training Decision Tree classifier...")
dt_classifier = DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=42)
dt_classifier.fit(X_clf_train_scaled, y_clf_train)

y_clf_pred_dt = dt_classifier.predict(X_clf_test_scaled)
y_clf_proba_dt = dt_classifier.predict_proba(X_clf_test_scaled)[:, 1]

acc_dt = accuracy_score(y_clf_test, y_clf_pred_dt)
prec_dt = precision_score(y_clf_test, y_clf_pred_dt)
rec_dt = recall_score(y_clf_test, y_clf_pred_dt)
f1_dt = f1_score(y_clf_test, y_clf_pred_dt)
roc_auc_dt = roc_auc_score(y_clf_test, y_clf_proba_dt)

print(f"\n✅ Decision Tree Classification Results:")
print(f"   • Accuracy:  {acc_dt:.4f} ({acc_dt*100:.2f}%)")
print(f"   • Precision: {prec_dt:.4f}")
print(f"   • Recall:    {rec_dt:.4f}")
print(f"   • F1-Score:  {f1_dt:.4f}")
print(f"   • ROC-AUC:   {roc_auc_dt:.4f}")

print(f"\n📋 Classification Report:")
print(classification_report(y_clf_test, y_clf_pred_dt, digits=4, target_names=['Class 0', 'Class 1']))

# =============================================================================
# PART 3: RANDOM FOREST CLASSIFIER
# =============================================================================
print("\n" + "=" * 80)
print("🌲 PART 3: RANDOM FOREST CLASSIFIER - Classification Problem")
print("=" * 80)

print("\n🔧 Training Random Forest classifier...")
rf_classifier = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=5, random_state=42)
rf_classifier.fit(X_clf_train_scaled, y_clf_train)

y_clf_pred_rf = rf_classifier.predict(X_clf_test_scaled)
y_clf_proba_rf = rf_classifier.predict_proba(X_clf_test_scaled)[:, 1]

acc_rf = accuracy_score(y_clf_test, y_clf_pred_rf)
prec_rf = precision_score(y_clf_test, y_clf_pred_rf)
rec_rf = recall_score(y_clf_test, y_clf_pred_rf)
f1_rf = f1_score(y_clf_test, y_clf_pred_rf)
roc_auc_rf = roc_auc_score(y_clf_test, y_clf_proba_rf)

print(f"\n✅ Random Forest Classification Results:")
print(f"   • Accuracy:  {acc_rf:.4f} ({acc_rf*100:.2f}%)")
print(f"   • Precision: {prec_rf:.4f}")
print(f"   • Recall:    {rec_rf:.4f}")
print(f"   • F1-Score:  {f1_rf:.4f}")
print(f"   • ROC-AUC:   {roc_auc_rf:.4f}")

print(f"\n📋 Classification Report:")
print(classification_report(y_clf_test, y_clf_pred_rf, digits=4, target_names=['Class 0', 'Class 1']))

# =============================================================================
# PART 4: VISUALIZATION - CONFUSION MATRICES (NOW SAVES BOTH GRAPHS)
# =============================================================================
print("\n" + "=" * 80)
print("📊 PART 4: VISUALIZATION - CONFUSION MATRICES")
print("=" * 80)

print("\n🔨 Creating confusion matrices...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Decision Tree Confusion Matrix
cm_dt = confusion_matrix(y_clf_test, y_clf_pred_dt)
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Blues', ax=axes[0])
axes[0].set_title('Decision Tree - Confusion Matrix', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Predicted Label', fontsize=12)
axes[0].set_ylabel('True Label', fontsize=12)
axes[0].set_xticks([0, 1])
axes[0].set_yticks([0, 1])

# Random Forest Confusion Matrix
cm_rf = confusion_matrix(y_clf_test, y_clf_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=axes[1])
axes[1].set_title('Random Forest - Confusion Matrix', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Predicted Label', fontsize=12)
axes[1].set_ylabel('True Label', fontsize=12)
axes[1].set_xticks([0, 1])
axes[1].set_yticks([0, 1])

plt.tight_layout()
plt.savefig('output/visualizations/confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Confusion matrices saved to: output/visualizations/confusion_matrices.png")

# =============================================================================
# PART 5: VISUALIZATION - ROC CURVES
# =============================================================================
print("\n" + "=" * 80)
print("📊 PART 5: VISUALIZATION - ROC CURVES")
print("=" * 80)

print("\n🔨 Creating ROC curves...")

fig, ax = plt.subplots(1, 1, figsize=(10, 8))

fpr_dt, tpr_dt, _ = roc_curve(y_clf_test, y_clf_proba_dt)
fpr_rf, tpr_rf, _ = roc_curve(y_clf_test, y_clf_proba_rf)

ax.plot(fpr_dt, tpr_dt, color='blue', lw=2, label=f'Decision Tree (AUC = {roc_auc_dt:.4f})')
ax.plot(fpr_rf, tpr_rf, color='green', lw=2, label=f'Random Forest (AUC = {roc_auc_rf:.4f})')
ax.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--', alpha=0.5, label='Random Classifier')

ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves - Decision Tree vs Random Forest', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)

plt.savefig('output/visualizations/roc_curves.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ ROC curves saved to: output/visualizations/roc_curves.png")

# =============================================================================
# PART 6: MODEL COMPARISON
# =============================================================================
print("\n" + "=" * 80)
print("📊 PART 6: MODEL COMPARISON TABLE")
print("=" * 80)

comparison_df = pd.DataFrame({
    'Model': ['Linear Regression', 'Decision Tree', 'Random Forest'],
    'Type': ['Regression', 'Classification', 'Classification'],
    'Primary Metric': [f'R² = {r2:.4f}', f'Accuracy = {acc_dt:.4f}', f'Accuracy = {acc_rf:.4f}'],
    'Accuracy/R²': [f'{r2:.4f}', f'{acc_dt:.4f}', f'{acc_rf:.4f}'],
    'Precision': ['N/A', f'{prec_dt:.4f}', f'{prec_rf:.4f}'],
    'Recall': ['N/A', f'{rec_dt:.4f}', f'{rec_rf:.4f}'],
    'F1-Score': ['N/A', f'{f1_dt:.4f}', f'{f1_rf:.4f}'],
    'ROC-AUC': ['N/A', f'{roc_auc_dt:.4f}', f'{roc_auc_rf:.4f}'],
    'MSE/RMSE': [f'{mse:.4f}/{rmse:.4f}', 'N/A', 'N/A']
})

print(comparison_df.to_string(index=False))

print(f"\n🏆 BEST CLASSIFICATION MODEL: Random Forest (Accuracy: {acc_rf*100:.2f}%)")
print(f"   Random Forest outperforms Decision Tree by {(acc_rf-acc_dt)*100:.2f}%")

# =============================================================================
# PART 7: SAVE ALL RESULTS
# =============================================================================
print("\n" + "=" * 80)
print("💾 PART 7: SAVING ALL RESULTS")
print("=" * 80)

results_df = pd.DataFrame({
    'Metric': ['MSE', 'RMSE', 'MAE', 'R2 Score', 
               'Accuracy DT', 'Precision DT', 'Recall DT', 'F1 DT', 'ROC-AUC DT',
               'Accuracy RF', 'Precision RF', 'Recall RF', 'F1 RF', 'ROC-AUC RF'],
    'Value': [mse, rmse, mae, r2, acc_dt, prec_dt, rec_dt, f1_dt, roc_auc_dt,
              acc_rf, prec_rf, rec_rf, f1_rf, roc_auc_rf]
})

results_df.to_csv('output/predictive_modeling_results.csv', index=False)
print(f"\n✓ Results saved to: output/predictive_modeling_results.csv")

summary_report = f"""
================================================================================
PREDICTIVE MODELING PROJECT - SUMMARY REPORT
================================================================================

LINEAR REGRESSION (Regression):
  • R² Score: {r2:.4f} ({r2*100:.2f}% accuracy)
  • RMSE: {rmse:.4f}
  • MSE: {mse:.4f}

DECISION TREE (Classification):
  • Accuracy: {acc_dt:.4f} ({acc_dt*100:.2f}%)
  • Precision: {prec_dt:.4f}
  • Recall: {rec_dt:.4f}
  • F1-Score: {f1_dt:.4f}
  • ROC-AUC: {roc_auc_dt:.4f}

RANDOM FOREST (Classification):
  • Accuracy: {acc_rf:.4f} ({acc_rf*100:.2f}%)
  • Precision: {prec_rf:.4f}
  • Recall: {rec_rf:.4f}
  • F1-Score: {f1_rf:.4f}
  • ROC-AUC: {roc_auc_rf:.4f}

BEST MODEL: Random Forest ({acc_rf*100:.2f}% accuracy)

VISUALIZATIONS GENERATED:
  • Confusion Matrices: output/visualizations/confusion_matrices.png
  • ROC Curves: output/visualizations/roc_curves.png

RESULTS FILE:
  • output/predictive_modeling_results.csv

================================================================================
"""

with open('output/summary_report.txt', 'w') as f:
    f.write(summary_report)

print(f"✓ Summary report saved to: output/summary_report.txt")

print("\n" + "=" * 80)
print("✅ PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 80)
print("\n📁 All outputs saved in 'output' folder:")
print("   • predictive_modeling_results.csv")
print("   • summary_report.txt")
print("   • visualizations/confusion_matrices.png (both confusion matrices)")
print("   • visualizations/roc_curves.png (ROC curve)")
print("\n🎓 You now have experience in:")
print("   ✓ Supervised learning (regression & classification)")
print("   ✓ Model training and testing")
print("   ✓ Model evaluation metrics")
print("   ✓ Performance visualization")
print("=" * 80)