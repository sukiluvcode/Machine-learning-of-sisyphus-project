import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold
import json
import joblib

# Set random seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Load training data with selected features
X_train_selected = np.load('X_train_selected.npy')
y_train = np.load('y_train.npy')

with open('selected_features.txt', 'r') as f:
    selected_features = [line.strip() for line in f.readlines()]

print(f"Training with {len(selected_features)} selected features:")
print(f"  {', '.join(selected_features)}")
print(f"\nStarting hyperparameter optimization...")

# Define parameter grid
# param_grid = {
#     'n_estimators': [100, 200, 300, 500],
#     'max_depth': [None, 10, 20, 30],
#     'min_samples_split': [2, 5, 10],
#     'min_samples_leaf': [1, 2, 4],
#     'max_features': ['sqrt', 'log2', None]
# }

# Alternative: Smaller grid for faster tuning
param_grid = {
    'n_estimators': [100, 300],
    'max_depth': [None, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', None]
}

# Create base model
rf = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1)

# Setup cross-validation
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

# Grid search with cross-validation
# For regression, we use R² and neg_mean_squared_error
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=cv,
    scoring='r2',  # Can also use 'neg_mean_squared_error' or 'neg_mean_absolute_error'
    n_jobs=-1,
    verbose=2,
    return_train_score=True
)

# Fit grid search
print("\nThis may take a while depending on your grid size...")
grid_search.fit(X_train_selected, y_train)

# Results
print("\n" + "="*70)
print("HYPERPARAMETER OPTIMIZATION RESULTS")
print("="*70)
print(f"Best cross-validation R² score: {grid_search.best_score_:.4f}")
print(f"\nBest parameters:")
for param, value in grid_search.best_params_.items():
    print(f"  {param}: {value}")

# Save best model and parameters
best_model = grid_search.best_estimator_

# Save using joblib for better model serialization
joblib.dump(best_model, 'best_rf_model.pkl')
print("\nBest model saved as 'best_rf_model.pkl'")

# Save best parameters
with open('best_parameters.json', 'w') as f:
    json.dump(grid_search.best_params_, f, indent=4)
print("Best parameters saved as 'best_parameters.json'")

# Show top 10 parameter combinations
print("\n" + "="*70)
print("TOP 10 PARAMETER COMBINATIONS")
print("="*70)
results_df = pd.DataFrame(grid_search.cv_results_)
results_df = results_df.sort_values('rank_test_score')
top_10 = results_df[['params', 'mean_test_score', 'std_test_score']].head(10)

for idx, row in enumerate(top_10.itertuples(), 1):
    print(f"\nRank {idx}:")
    print(f"  R² Score: {row.mean_test_score:.4f} (+/- {row.std_test_score:.4f})")
    print(f"  Params: {row.params}")

# Save full results
results_df.to_csv('grid_search_results.csv', index=False)
print("\nFull results saved to 'grid_search_results.csv'")