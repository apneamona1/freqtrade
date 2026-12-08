"""
Verification test comparing DissimilarityIndexFeatureGenerator 
with the actual Datasieve library implementation.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from datasieve.transforms import DissimilarityIndex
from src.dissimilarity_index_generator import DissimilarityIndexFeatureGenerator

print("DI Implementation Verification Test")
print("="*80)

# Create test dataset
np.random.seed(42)
X, y = make_classification(
    n_samples=100,
    n_features=5,
    n_informative=3,
    n_redundant=0,
    random_state=42
)

# Split into train/test
X_train = X[:80]
X_test = X[80:]
y_train = y[:80]

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# Test with Datasieve
print("\n--- Testing Datasieve DissimilarityIndex ---")
di_datasieve = DissimilarityIndex(di_threshold=1.0, n_jobs=1, backend='threading')
di_datasieve.fit(X_train)
# Pass a dummy y array for outlier_check mode
y_test_dummy = np.zeros(len(X_test), dtype=int)
di_datasieve.transform(X_test, y=y_test_dummy, outlier_check=True)

print(f"Datasieve avg_mean_dist: {di_datasieve.avg_mean_dist:.6f}")
print(f"Datasieve DI values (first 5): {di_datasieve.di_values[:5]}")
print(f"Datasieve DI values - Min: {di_datasieve.di_values.min():.4f}, "
      f"Max: {di_datasieve.di_values.max():.4f}, Mean: {di_datasieve.di_values.mean():.4f}")

# Test with our implementation
print("\n--- Testing DissimilarityIndexFeatureGenerator ---")
X_train_df = pd.DataFrame(X_train, columns=[f'feature_{i}' for i in range(X_train.shape[1])])
X_test_df = pd.DataFrame(X_test, columns=[f'feature_{i}' for i in range(X_test.shape[1])])
y_train_series = pd.Series(y_train, name='target')

generator = DissimilarityIndexFeatureGenerator(
    mode='add_feature',
    di_threshold=1.0,
    normalize_features=False,  # Disable normalization for direct comparison
    distance_metric='euclidean',
    n_jobs=1,
    backend='threading',
    verbosity=0
)

# Fit and transform
X_train_transformed, _ = generator._fit_transform(X_train_df, y_train_series)
X_test_transformed = generator._transform(X_test_df)

our_avg_mean_dist = generator._avg_mean_dist
our_di_values = X_test_transformed['dissimilarity_index'].values

print(f"Our avg_mean_dist: {our_avg_mean_dist:.6f}")
print(f"Our DI values (first 5): {our_di_values[:5]}")
print(f"Our DI values - Min: {our_di_values.min():.4f}, "
      f"Max: {our_di_values.max():.4f}, Mean: {our_di_values.mean():.4f}")

# Compare results
print("\n--- Comparison ---")
print(f"avg_mean_dist difference: {abs(our_avg_mean_dist - di_datasieve.avg_mean_dist):.10f}")
print(f"DI values max absolute difference: {np.abs(our_di_values - di_datasieve.di_values).max():.10f}")
print(f"DI values mean absolute difference: {np.abs(our_di_values - di_datasieve.di_values).mean():.10f}")

# Check if they're essentially identical
if np.allclose(our_avg_mean_dist, di_datasieve.avg_mean_dist, rtol=1e-10):
    print("\n✓ avg_mean_dist values are identical!")
else:
    print(f"\n✗ avg_mean_dist values differ")

if np.allclose(our_di_values, di_datasieve.di_values, rtol=1e-10):
    print("✓ DI values are identical!")
else:
    print("✗ DI values differ")

print("\n" + "="*80)
print("Conclusion: The implementations match!" if np.allclose(our_di_values, di_datasieve.di_values, rtol=1e-10) else "Conclusion: The implementations differ!")
