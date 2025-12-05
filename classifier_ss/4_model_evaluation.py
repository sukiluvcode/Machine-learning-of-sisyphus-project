import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, f1_score)
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Load test data
X_train = np.load('X_train.npy')
y_train = np.load('y_train.npy', allow_pickle=True)
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy', allow_pickle=True)

# Load selected features mask and apply to test data
selected_mask = np.load('selected_features_mask.npy')
X_test_selected = X_test[:, selected_mask]

with open('selected_features.txt', 'r') as f:
    selected_features = [line.strip() for line in f.readlines()]

# Load best model
best_model = joblib.load('best_rf_model.pkl')

print("="*70)
print("MODEL EVALUATION ON TEST SET")
print("="*70)
print(f"Using {len(selected_features)} selected features:")
print(f"  {', '.join(selected_features)}")
print(f"\nTest set size: {len(y_test)} samples")

# Make predictions
y_pred = best_model.predict(X_test_selected)
y_pred_proba = best_model.predict_proba(X_test_selected)

# Calculate metrics
test_accuracy = accuracy_score(y_test, y_pred)
test_f1_macro = f1_score(y_test, y_pred, average='macro')
test_f1_weighted = f1_score(y_test, y_pred, average='weighted')

print("\n" + "="*70)
print("OVERALL METRICS")
print("="*70)
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Macro F1-Score: {test_f1_macro:.4f}")
print(f"Weighted F1-Score: {test_f1_weighted:.4f}")

# Classification report
print("\n" + "="*70)
print("CLASSIFICATION REPORT")
print("="*70)
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
classes = np.unique(y_test)

print("\n" + "="*70)
print("CONFUSION MATRIX")
print("="*70)
cm_df = pd.DataFrame(cm, index=classes, columns=classes)
print(cm_df)

# Plot confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=classes, yticklabels=classes)
plt.title('Confusion Matrix - Test Set')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300)
print("\nConfusion matrix plot saved as 'confusion_matrix.png'")

# Feature importance from best model
feature_importance = best_model.feature_importances_
importance_df = pd.DataFrame({
    'Feature': selected_features,
    'Importance': feature_importance
}).sort_values('Importance', ascending=False)

print("\n" + "="*70)
print("FEATURE IMPORTANCE (from best model)")
print("="*70)
print(importance_df.to_string(index=False))

# Plot feature importance
plt.figure(figsize=(10, 6))
plt.barh(importance_df['Feature'], importance_df['Importance'])
plt.xlabel('Importance')
plt.title('Feature Importance in Best Model')
plt.tight_layout()
plt.savefig('final_feature_importance.png', dpi=300)
print("\nFeature importance plot saved as 'final_feature_importance.png'")

# Save predictions
predictions_df = pd.DataFrame({
    'True_Label': y_test,
    'Predicted_Label': y_pred,
    'Correct': y_test == y_pred
})

# Add prediction probabilities for each class
for i, class_label in enumerate(classes):
    predictions_df[f'Prob_{class_label}'] = y_pred_proba[:, i]

predictions_df.to_csv('test_predictions.csv', index=False)
print("\nPredictions saved to 'test_predictions.csv'")

# Summary statistics
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"Total test samples: {len(y_test)}")
print(f"Correct predictions: {(y_test == y_pred).sum()}")
print(f"Incorrect predictions: {(y_test != y_pred).sum()}")
print(f"Accuracy: {test_accuracy:.2%}")