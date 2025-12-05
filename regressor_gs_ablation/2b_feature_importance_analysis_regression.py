import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt

# Set random seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Load data
X_train = np.load('X_train.npy')
y_train = np.load('y_train.npy')
with open('feature_names.txt', 'r') as f:
    feature_names = [line.strip() for line in f.readlines()]

print("Analyzing feature importance with two methods...")

# Train a Random Forest for feature importance analysis
rf = RandomForestRegressor(
    n_estimators=100,
    random_state=RANDOM_SEED,
    n_jobs=-1
)
rf.fit(X_train, y_train)

# Method 1: Built-in feature importance (MDI - Mean Decrease in Impurity)
mdi_importance = rf.feature_importances_

# Method 2: Permutation importance (more reliable)
perm_importance = permutation_importance(
    rf, X_train, y_train,
    n_repeats=10,
    random_state=RANDOM_SEED,
    n_jobs=-1,
    scoring='r2'  # Use R² for regression
)

# Create comparison dataframe
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'MDI_Importance': mdi_importance,
    'Permutation_Importance': perm_importance.importances_mean,
    'Permutation_Std': perm_importance.importances_std
})

# Sort by permutation importance
importance_df = importance_df.sort_values('Permutation_Importance', ascending=False)

print("\n" + "="*70)
print("FEATURE IMPORTANCE COMPARISON")
print("="*70)
print(importance_df.to_string(index=False))

# Feature name mapping for plotting
name_standardized = {
    'VEC': r'$\mathit{VEC}$',
    'deltaSmix': r'$\Delta \mathit{S}_{\mathrm{mix}}$',
    'deltaHmix': r'$\Delta \mathit{H}_{\mathrm{mix}}$',
    'Tm': r'$\mathit{T}_{\mathrm{m}}$',
    'omega': r'$\Omega$',
    'gamma': r'$\gamma$',
    'deltar': r'$\delta\mathrm{r}$',
    'chi_pauling': r'$\Delta\chi$',
    'Bulk_modulus': r'$\mathit{K}$',
    'Shear_modulus': r'$\mathit{G}$',
    'grain_size_um': r'$\mathit{D}$'
}

# Create visualization - only MDI importance
fig, ax = plt.subplots(figsize=(8, 6))

# Sort by MDI importance
sorted_mdi = importance_df.sort_values('MDI_Importance', ascending=True)

# Map feature names to standardized names
display_names = [name_standardized.get(feat, feat) for feat in sorted_mdi['Feature']]

# Plot MDI Importance
ax.barh(display_names, sorted_mdi['MDI_Importance'])
ax.set_xlabel('MDI Importance')
ax.set_title('Feature Importance (MDI)')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('feature_importance_comparison.png', dpi=300, bbox_inches='tight')
print("\nPlot saved as 'feature_importance_comparison.png'")

# Save importance scores
importance_df.to_csv('feature_importance_scores.csv', index=False)
print("Importance scores saved to 'feature_importance_scores.csv'")

# Recommendation based on threshold
print("\n" + "="*70)
print("RECOMMENDATION")
print("="*70)
threshold = 0.01  # Keep features with >1% permutation importance
recommended_features = importance_df[
    importance_df['Permutation_Importance'] > threshold
]['Feature'].tolist()

print(f"Features with permutation importance > {threshold}:")
for feat in recommended_features:
    perm_val = importance_df[importance_df['Feature'] == feat]['Permutation_Importance'].values[0]
    print(f"  - {feat}: {perm_val:.4f}")

print(f"\nTotal: {len(recommended_features)} features recommended")
