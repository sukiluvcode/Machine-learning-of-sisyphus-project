import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Load your dataset
df = pd.read_csv('../dataset/df_phase_ss_im_cleaned_wp.csv')  # Replace with your file path


# Separate features and target
# Exclude 'composition' and 'phase' columns
feature_columns = ['deltaHmix', 'deltaSmix', 'Tm', 'VEC', 
                   'omega', 'deltar', 'gamma', 'chi_pauling']

# Count occurrences per class
counts = df['phase'].value_counts()
rare_classes = counts[counts < 2].index

# Remove rows with extremely rare classes
df_filtered = df[~df['phase'].isin(rare_classes)]

X = df_filtered[feature_columns]
y = df_filtered['phase']

# Split into 80% train and 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=RANDOM_SEED,
    stratify=y  # Maintains class distribution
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
print(f"\nClass distribution in training set:")
print(y_train.value_counts())
print(f"\nClass distribution in test set:")
print(y_test.value_counts())