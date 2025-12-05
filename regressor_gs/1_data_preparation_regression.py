import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Load your dataset
df = pd.read_csv('../dataset/tensile_with_grain_size_wp.csv')  # Replace with your file path

# Separate features and target
# Exclude 'composition' (not a feature) and 'yield_strength_mpa' (target)
feature_columns = ['deltaHmix', 'deltaSmix', 'Tm', 'VEC', 
                   'omega', 'deltar', 'gamma', 'chi_pauling',
                   'Bulk_modulus', 'Shear_modulus', 'grain_size_um']

X = df[feature_columns]
y = df['yield_strength_mpa']

# Split into 80% train and 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=RANDOM_SEED
)

# Save the splits for use in other scripts
np.save('X_train.npy', X_train.values)
np.save('X_test.npy', X_test.values)
np.save('y_train.npy', y_train.values)
np.save('y_test.npy', y_test.values)

# Save feature names
with open('feature_names.txt', 'w') as f:
    f.write('\n'.join(feature_columns))

print(f"Data split complete:")
print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
print(f"Number of features: {X_train.shape[1]}")
print(f"\nTarget variable statistics (training set):")
print(f"  Mean: {y_train.mean():.2f} MPa")
print(f"  Std: {y_train.std():.2f} MPa")
print(f"  Min: {y_train.min():.2f} MPa")
print(f"  Max: {y_train.max():.2f} MPa")
print(f"\nTarget variable statistics (test set):")
print(f"  Mean: {y_test.mean():.2f} MPa")
print(f"  Std: {y_test.std():.2f} MPa")
print(f"  Min: {y_test.min():.2f} MPa")
print(f"  Max: {y_test.max():.2f} MPa")