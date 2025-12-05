import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (r2_score, mean_squared_error, mean_absolute_error,
                             mean_absolute_percentage_error)
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Load test data
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')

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

# Calculate metrics
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred)

print("\n" + "="*70)
print("OVERALL METRICS")
print("="*70)
print(f"R² Score: {r2:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} MPa")
print(f"Mean Absolute Error (MAE): {mae:.2f} MPa")
print(f"Mean Absolute Percentage Error (MAPE): {mape*100:.2f}%")

# Additional statistics
residuals = y_test - y_pred
print("\n" + "="*70)
print("RESIDUAL STATISTICS")
print("="*70)
print(f"Mean Residual: {residuals.mean():.2f} MPa")
print(f"Std Residual: {residuals.std():.2f} MPa")
print(f"Min Residual: {residuals.min():.2f} MPa")
print(f"Max Residual: {residuals.max():.2f} MPa")

# Create comprehensive plots
fig = plt.figure(figsize=(16, 10))

# Plot 1: Predicted vs Actual
ax1 = plt.subplot(2, 3, 1)
plt.scatter(y_test, y_pred, alpha=0.6, edgecolors='k', linewidth=0.5)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Yield Strength (MPa)')
plt.ylabel('Predicted Yield Strength (MPa)')
plt.title(f'Predicted vs Actual\nR² = {r2:.4f}')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Residuals vs Predicted
ax2 = plt.subplot(2, 3, 2)
plt.scatter(y_pred, residuals, alpha=0.6, edgecolors='k', linewidth=0.5)
plt.axhline(y=0, color='r', linestyle='--', lw=2)
plt.xlabel('Predicted Yield Strength (MPa)')
plt.ylabel('Residuals (MPa)')
plt.title('Residual Plot')
plt.grid(True, alpha=0.3)

# Plot 3: Residuals distribution
ax3 = plt.subplot(2, 3, 3)
plt.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
plt.axvline(x=0, color='r', linestyle='--', lw=2)
plt.xlabel('Residuals (MPa)')
plt.ylabel('Frequency')
plt.title('Residual Distribution')
plt.grid(True, alpha=0.3)

# Plot 4: Feature importance
feature_importance = best_model.feature_importances_
importance_df = pd.DataFrame({
    'Feature': selected_features,
    'Importance': feature_importance
}).sort_values('Importance', ascending=True)

ax4 = plt.subplot(2, 3, 4)
plt.barh(importance_df['Feature'], importance_df['Importance'])
plt.xlabel('Importance')
plt.title('Feature Importance in Best Model')
plt.grid(True, alpha=0.3)

# Plot 5: Error distribution by magnitude
ax5 = plt.subplot(2, 3, 5)
abs_errors = np.abs(residuals)
plt.scatter(y_test, abs_errors, alpha=0.6, edgecolors='k', linewidth=0.5)
plt.xlabel('Actual Yield Strength (MPa)')
plt.ylabel('Absolute Error (MPa)')
plt.title('Absolute Error vs Actual Value')
plt.grid(True, alpha=0.3)

# Plot 6: Q-Q plot for residuals
ax6 = plt.subplot(2, 3, 6)
from scipy import stats
stats.probplot(residuals, dist="norm", plot=plt)
plt.title('Q-Q Plot (Residuals)')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('regression_evaluation_plots.png', dpi=300)
print("\nComprehensive plots saved as 'regression_evaluation_plots.png'")

# Feature importance table
print("\n" + "="*70)
print("FEATURE IMPORTANCE (from best model)")
print("="*70)
importance_df_sorted = importance_df.sort_values('Importance', ascending=False)
print(importance_df_sorted.to_string(index=False))

# Save predictions
predictions_df = pd.DataFrame({
    'Actual_Yield_Strength_MPa': y_test,
    'Predicted_Yield_Strength_MPa': y_pred,
    'Residual_MPa': residuals,
    'Absolute_Error_MPa': abs_errors,
    'Percent_Error': (abs_errors / y_test) * 100
})

predictions_df.to_csv('test_predictions.csv', index=False)
print("\nPredictions saved to 'test_predictions.csv'")

# Summary statistics
print("\n" + "="*70)
print("PREDICTION QUALITY SUMMARY")
print("="*70)
print(f"Samples within ±50 MPa: {(abs_errors <= 50).sum()} ({(abs_errors <= 50).sum()/len(y_test)*100:.1f}%)")
print(f"Samples within ±100 MPa: {(abs_errors <= 100).sum()} ({(abs_errors <= 100).sum()/len(y_test)*100:.1f}%)")
print(f"Samples within ±150 MPa: {(abs_errors <= 150).sum()} ({(abs_errors <= 150).sum()/len(y_test)*100:.1f}%)")

print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)
print(f"Test R² Score: {r2:.4f}")
print(f"Test RMSE: {rmse:.2f} MPa")
print(f"Test MAE: {mae:.2f} MPa")