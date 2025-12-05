import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt

# Set random seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Load data
X_train = np.load('X_train.npy')
y_train = np.load('y_train.npy', allow_pickle=True)
with open('feature_names.txt', 'r') as f:
    feature_names = [line.strip() for line in f.readlines()]

print("Starting feature selection with RFECV...")
print(f"Initial number of features: {len(feature_names)}")

# Create base Random Forest classifier
rf_base = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_SEED,
    n_jobs=-1
)

# RFECV: Recursive Feature Elimination with Cross-Validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
rfecv = RFECV(
    estimator=rf_base,
    step=1,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1
)

# Fit RFECV
rfecv.fit(X_train, y_train)

# Get CV scores
cv_scores = rfecv.cv_results_['mean_test_score']
cv_std = rfecv.cv_results_['std_test_score']

print(f"\nRFECV suggested optimal features: {rfecv.n_features_}")
print(f"Max CV accuracy: {max(cv_scores):.4f}")

# ============================================================
# OPTIMIZED SELECTION: Find minimal stable feature set
# ============================================================

# Elbow method: find where slope changes significantly (unconstrained)
def find_elbow_point(scores):
    """Find elbow using the point of maximum curvature"""
    n = len(scores)
    if n < 3:
        return n
    
    # Normalize indices and scores
    indices = np.arange(n)
    indices_norm = (indices - indices.min()) / (indices.max() - indices.min())
    scores_norm = (scores - scores.min()) / (scores.max() - scores.min())
    
    # Calculate distance from each point to line connecting first and last point
    line_start = np.array([0, scores_norm[0]])
    line_end = np.array([1, scores_norm[-1]])
    
    distances = []
    for i in range(n):
        point = np.array([indices_norm[i], scores_norm[i]])
        dist = np.abs(np.cross(line_end - line_start, line_start - point)) / np.linalg.norm(line_end - line_start)
        distances.append(dist)
    
    return np.argmax(distances) + 1


def find_optimal_features_conservative(scores, std_scores, 
                                       threshold_pct=0.01, 
                                       stability_window=3):
    """
    Find the minimal number of features where performance stabilizes.
    
    Parameters:
    - threshold_pct: Max acceptable accuracy drop from peak (default 1%)
    - stability_window: Number of consecutive features to check for stability
    
    Returns:
    - optimal_n_features: Recommended number of features
    """
    max_score = max(scores)
    threshold = max_score * (1 - threshold_pct)
    
    # Find first point that reaches threshold and stays stable
    for i in range(len(scores) - stability_window + 1):
        window_scores = scores[i:i + stability_window]
        
        # Check if all scores in window are above threshold
        if all(s >= threshold for s in window_scores):
            # Check stability: small variance in the window
            if max(window_scores) - min(window_scores) < 0.005:  # 0.5% variation
                return i + 1  # +1 because indices start at 0
    
    # Fallback: return RFECV's choice
    return len(scores)


def find_optimal_features_balanced(scores, max_drop_pct=0.02):
    """
    Balanced approach: Find elbow point but with a maximum acceptable drop.
    
    This method finds the elbow point (diminishing returns) but ensures
    we don't sacrifice too much accuracy for simplicity.
    
    Parameters:
    - max_drop_pct: Maximum acceptable accuracy drop from peak (default 2%)
    
    Returns:
    - optimal_n_features: Recommended number of features
    """
    max_score = max(scores)
    min_acceptable_score = max_score * (1 - max_drop_pct)
    
    # Find elbow point using maximum curvature
    elbow_idx = find_elbow_point(scores) - 1  # -1 to convert to 0-indexed
    
    # Check if elbow point meets the minimum acceptable accuracy
    if scores[elbow_idx] >= min_acceptable_score:
        return elbow_idx + 1
    
    # If elbow point is too low, find the minimum number of features
    # that meets the acceptable accuracy threshold
    for i in range(len(scores)):
        if scores[i] >= min_acceptable_score:
            return i + 1
    
    # Fallback: return the point with maximum score
    return np.argmax(scores) + 1

# Calculate marginal gains
marginal_gains = np.diff(cv_scores)

# Find optimal using different strategies
optimal_conservative = find_optimal_features_conservative(cv_scores, cv_std, 
                                                          threshold_pct=0.01, 
                                                          stability_window=3)

# Balanced approach: Elbow with maximum acceptable drop
MAX_ACCEPTABLE_DROP = 0.02  # 2% maximum drop - ADJUST THIS VALUE
optimal_balanced = find_optimal_features_balanced(cv_scores, 
                                                   max_drop_pct=MAX_ACCEPTABLE_DROP)

optimal_elbow = find_elbow_point(cv_scores)

print("\n" + "="*60)
print("OPTIMAL FEATURE SELECTION RESULTS")
print("="*60)
print(f"\n1. Conservative (1% from peak, stable): {optimal_conservative} features")
print(f"   - Accuracy: {cv_scores[optimal_conservative-1]:.4f}")
print(f"   - Drop from peak: {(max(cv_scores) - cv_scores[optimal_conservative-1])*100:.2f}%")

print(f"\n2. Balanced (Elbow + {MAX_ACCEPTABLE_DROP*100:.0f}% max drop): {optimal_balanced} features")
print(f"   - Accuracy: {cv_scores[optimal_balanced-1]:.4f}")
print(f"   - Drop from peak: {(max(cv_scores) - cv_scores[optimal_balanced-1])*100:.2f}%")
print(f"   - Status: {'✓ Acceptable' if (max(cv_scores) - cv_scores[optimal_balanced-1]) <= MAX_ACCEPTABLE_DROP else '✗ Exceeds threshold'}")

print(f"\n3. Elbow method (unconstrained): {optimal_elbow} features")
print(f"   - Accuracy: {cv_scores[optimal_elbow-1]:.4f}")
print(f"   - Drop from peak: {(max(cv_scores) - cv_scores[optimal_elbow-1])*100:.2f}%")

print(f"\n4. RFECV default (max accuracy): {rfecv.n_features_} features")
print(f"   - Accuracy: {cv_scores[rfecv.n_features_-1]:.4f}")

# ============================================================
# CHOOSE YOUR SELECTION STRATEGY
# ============================================================
# Options: 'conservative', 'balanced', 'elbow', 'rfecv'
SELECTION_STRATEGY = 'balanced'  # RECOMMENDED: Best of both worlds

strategy_map = {
    # 'conservative': optimal_conservative,
    'balanced': optimal_balanced,
    'elbow': optimal_elbow,
    'rfecv': rfecv.n_features_
}

recommended_n = strategy_map[SELECTION_STRATEGY]
print(f"\n{'*'*60}")
print(f"SELECTED STRATEGY: {SELECTION_STRATEGY.upper()}")
print(f"RECOMMENDED: {recommended_n} features")
if SELECTION_STRATEGY == 'balanced':
    print(f"(Elbow point with max {MAX_ACCEPTABLE_DROP*100:.0f}% drop constraint)")
print(f"{'*'*60}")

# Get the recommended features
# Re-run RFECV with fixed number of features
from sklearn.feature_selection import RFE

rfe_recommended = RFE(
    estimator=rf_base,
    n_features_to_select=recommended_n,
    step=1
)
rfe_recommended.fit(X_train, y_train)

selected_features = [f for f, selected in zip(feature_names, rfe_recommended.support_) if selected]
selected_indices = np.where(rfe_recommended.support_)[0]

print(f"\nSelected {len(selected_features)} features:")
for i, feat in enumerate(selected_features, 1):
    print(f"  {i}. {feat}")

# Save results
np.save('selected_features_mask_optimized.npy', rfe_recommended.support_)
with open('selected_features_optimized.txt', 'w') as f:
    f.write('\n'.join(selected_features))

X_train_selected = X_train[:, selected_indices]
np.save('X_train_selected_optimized.npy', X_train_selected)

# ============================================================
# VISUALIZATION
# ============================================================

fig, axes = plt.subplots(1, 1, figsize=(8, 6), dpi=300)

# Plot 1: CV scores with all recommendations
ax1 = axes
x_range = range(1, len(cv_scores) + 1)
ax1.plot(x_range, cv_scores, marker='o', linewidth=2, markersize=4, label='CV Accuracy')
ax1.fill_between(x_range, 
                  cv_scores - cv_std, 
                  cv_scores + cv_std, 
                  alpha=0.2, label='±1 Std Dev')

# Mark different optimal points
# ax1.axvline(x=optimal_conservative, color='green', linestyle='--', linewidth=2,
            # label=f'Conservative: {optimal_conservative} features')
ax1.axvline(x=optimal_balanced, color='blue', linestyle='--', linewidth=2.5,
            label=f'Balanced: {optimal_balanced} features', zorder=5)
ax1.axvline(x=optimal_elbow, color='orange', linestyle='--', linewidth=2,
            label=f'Elbow: {optimal_elbow} features')
ax1.axvline(x=rfecv.n_features_, color='red', linestyle='--', linewidth=2,
            label=f'RFECV: {rfecv.n_features_} features')

# Mark acceptable threshold
threshold_line = max(cv_scores) * (1 - MAX_ACCEPTABLE_DROP)
ax1.axhline(y=threshold_line, color='purple', linestyle=':', linewidth=2, alpha=0.7,
            label=f'{MAX_ACCEPTABLE_DROP*100:.0f}% drop threshold')

ax1.set_xlabel('Number of Features', fontsize=16)
ax1.set_ylabel('Cross-Validation Accuracy', fontsize=16)
ax1.set_title('Feature selection for solid solution classifier', 
              fontsize=18, fontweight='bold')
ax1.legend(loc='lower right', fontsize=12)
ax1.grid(True, alpha=0.3)

# Plot 2: Marginal gains
# ax2 = axes[1]
# ax2.plot(range(2, len(cv_scores) + 1), marginal_gains, 
#          marker='o', linewidth=2, markersize=4, color='purple')
# ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
# ax2.axvline(x=optimal_balanced, color='blue', linestyle='--', linewidth=2.5,
#             label=f'Recommended: {optimal_balanced} features', zorder=5)
# ax2.set_xlabel('Number of Features', fontsize=12)
# ax2.set_ylabel('Marginal Accuracy Gain', fontsize=12)
# ax2.set_title('Marginal Gain per Additional Feature', fontsize=14, fontweight='bold')
# ax2.legend()
# ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('rfecv_optimized_feature_selection.png', dpi=300, bbox_inches='tight')
print("\nPlot saved as 'rfecv_optimized_feature_selection.png'")

# Print summary statistics
print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)
print(f"\nCV Scores by number of features:")
for n_feat, score, std in zip(range(1, len(cv_scores) + 1), cv_scores, cv_std):
    marker = ""
    if n_feat == recommended_n:
        marker = " ← RECOMMENDED"
    elif n_feat == rfecv.n_features_:
        marker = " ← RFECV choice"
    print(f"  {n_feat:2d} features: {score:.4f} (±{std:.4f}){marker}")

print(f"\nFinal selected training data shape: {X_train_selected.shape}")
print(f"Feature reduction: {len(feature_names)} → {recommended_n} ({recommended_n/len(feature_names)*100:.1f}% retained)")
print("="*60)