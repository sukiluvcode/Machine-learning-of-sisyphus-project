import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFECV
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

# Set random seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Load data
X_train = np.load('X_train.npy')
y_train = np.load('y_train.npy')

with open('feature_names.txt', 'r') as f:
    feature_names = [line.strip() for line in f.readlines()]

print("Starting feature selection with RFECV...")
print(f"Initial number of features: {len(feature_names)}")

# Create base Random Forest regressor
rf_base = RandomForestRegressor(
    n_estimators=100,
    random_state=RANDOM_SEED,
    n_jobs=-1
)

# RFECV: Recursive Feature Elimination with Cross-Validation
# Uses 5-fold CV to find optimal number of features
# For regression, we use R² score
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

rfecv = RFECV(
    estimator=rf_base,
    step=1,  # Remove 1 feature at a time
    cv=cv,
    scoring='r2',  # R² score for regression
    n_jobs=-1
)

# Fit RFECV
rfecv.fit(X_train, y_train)

# Get selected features
selected_features = [f for f, selected in zip(feature_names, rfecv.support_) if selected]
selected_indices = np.where(rfecv.support_)[0]

print(f"\nOptimal number of features: {rfecv.n_features_}")
print(f"Selected features: {selected_features}")
print(f"\nCV R² scores by number of features:")
for n_feat, score in enumerate(rfecv.cv_results_['mean_test_score'], 1):
    print(f"  {n_feat} features: {score:.4f}")

# Save selected features
np.save('selected_features_mask.npy', rfecv.support_)
with open('selected_features.txt', 'w') as f:
    f.write('\n'.join(selected_features))

# Plot CV scores vs number of features
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(rfecv.cv_results_['mean_test_score']) + 1),
         rfecv.cv_results_['mean_test_score'], 
         marker='o')
plt.xlabel('Number of Features')
plt.ylabel('Cross-Validation R² Score')
plt.title('RFECV: Optimal Number of Features (Regression)')
plt.axvline(x=rfecv.n_features_, color='r', linestyle='--', 
            label=f'Optimal: {rfecv.n_features_} features')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('rfecv_feature_selection.png', dpi=300)
print("\nPlot saved as 'rfecv_feature_selection.png'")

# Transform training data to use only selected features
X_train_selected = X_train[:, selected_indices]
np.save('X_train_selected.npy', X_train_selected)

print(f"\nSelected training data shape: {X_train_selected.shape}")