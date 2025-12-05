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

# Create visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: MDI Importance
sorted_mdi = importance_df.sort_values('MDI_Importance', ascending=True)
axes[0].barh(sorted_mdi['Feature'], sorted_mdi['MDI_Importance'])
axes[0].set_xlabel('MDI Importance')
axes[0].set_title('Built-in Feature Importance (MDI)')
axes[0].grid(True, alpha=0.3)

# Plot 2: Permutation Importance with error bars
sorted_perm = importance_df.sort_values('Permutation_Importance', ascending=True)
axes[1].barh(sorted_perm['Feature'], sorted_perm['Permutation_Importance'],
            xerr=sorted_perm['Permutation_Std'])
axes[1].set_xlabel('Permutation Importance (R² decrease)')
axes[1].set_title('Permutation Importance (More Reliable)')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('feature_importance_comparison.png', dpi=300)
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