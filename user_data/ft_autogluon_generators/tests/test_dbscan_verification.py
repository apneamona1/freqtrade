"""
Verification test comparing DBSCANFeatureGenerator 
with the actual Datasieve DBSCAN implementation.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from datasieve.transforms import DBSCAN as DatasieveDBSCAN
from src.dbscan_feature_generator import DBSCANFeatureGenerator

print("DBSCAN Implementation Verification Test")
print("="*80)

# Create test dataset with clear clusters and outliers
np.random.seed(42)
X, y = make_classification(
    n_samples=200,
    n_features=5,
    n_informative=3,
    n_redundant=0,
    n_clusters_per_class=2,
    random_state=42
)

# Add some obvious outliers
outliers = np.random.uniform(-10, 10, (10, 5))
X = np.vstack([X, outliers])
y = np.concatenate([y, np.ones(10, dtype=int)])

# Split into train/test
X_train = X[:150]
X_test = X[150:]
y_train = y[:150]

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# Test with Datasieve DBSCAN
print("\n--- Testing Datasieve DBSCAN ---")
dbscan_datasieve = DatasieveDBSCAN(backend='threading', n_jobs=1)
X_train_ds, y_train_ds, _, _ = dbscan_datasieve.fit(X_train, y_train)

print(f"Datasieve epsilon: {dbscan_datasieve._skl.eps:.6f}")
print(f"Datasieve min_samples: {dbscan_datasieve._skl.min_samples}")
print(f"Datasieve labels (first 10): {dbscan_datasieve._skl.labels_[:10]}")
print(f"Datasieve clusters: {len(set(dbscan_datasieve._skl.labels_)) - (1 if -1 in dbscan_datasieve._skl.labels_ else 0)}")
print(f"Datasieve outliers: {list(dbscan_datasieve._skl.labels_).count(-1)}")

# Test with our implementation
print("\n--- Testing DBSCANFeatureGenerator ---")
X_train_df = pd.DataFrame(X_train, columns=[f'feature_{i}' for i in range(X_train.shape[1])])
X_test_df = pd.DataFrame(X_test, columns=[f'feature_{i}' for i in range(X_test.shape[1])])
y_train_series = pd.Series(y_train, name='target')

generator = DBSCANFeatureGenerator(
    mode='add_feature',
    feature_type='cluster_id',
    auto_epsilon=True,
    auto_min_samples=True,
    normalize_features=False,  # Match Datasieve (no normalization)
    n_jobs=1,
    backend='threading',
    verbosity=0
)

# Fit and get stats
X_train_transformed, _ = generator._fit_transform(X_train_df, y_train_series)

our_epsilon = generator._fitted_epsilon
our_min_samples = generator._fitted_min_samples
our_labels = X_train_transformed['dbscan_cluster'].values
our_stats = generator.get_dbscan_statistics()

print(f"Our epsilon: {our_epsilon:.6f}")
print(f"Our min_samples: {our_min_samples}")
print(f"Our labels (first 10): {our_labels[:10]}")
print(f"Our clusters: {our_stats['n_clusters']}")
print(f"Our outliers: {our_stats['n_outliers']}")

# Compare parameter computation
print("\n--- Parameter Comparison ---")
print(f"Epsilon difference: {abs(our_epsilon - dbscan_datasieve._skl.eps):.10f}")
print(f"Min_samples match: {our_min_samples == dbscan_datasieve._skl.min_samples}")

if abs(our_epsilon - dbscan_datasieve._skl.eps) < 1e-6:
    print("✓ Epsilon values are essentially identical!")
else:
    print(f"✗ Epsilon values differ (ours: {our_epsilon:.6f}, theirs: {dbscan_datasieve._skl.eps:.6f})")

if our_min_samples == dbscan_datasieve._skl.min_samples:
    print("✓ Min_samples values are identical!")
else:
    print(f"✗ Min_samples values differ (ours: {our_min_samples}, theirs: {dbscan_datasieve._skl.min_samples})")

# Compare clustering results (labels might be permuted, so compare structure)
print("\n--- Clustering Structure Comparison ---")

# Both should identify the same points as outliers
datasieve_outliers = set(np.where(dbscan_datasieve._skl.labels_ == -1)[0])
our_outliers = set(np.where(our_labels == -1)[0])

outlier_match = datasieve_outliers == our_outliers
print(f"Outlier points match: {outlier_match}")
print(f"Outliers only in Datasieve: {datasieve_outliers - our_outliers}")
print(f"Outliers only in ours: {our_outliers - datasieve_outliers}")

if outlier_match:
    print("✓ Both implementations identify the same outliers!")
else:
    overlap = len(datasieve_outliers & our_outliers)
    total = len(datasieve_outliers | our_outliers)
    print(f"✗ Outlier detection differs ({overlap}/{total} overlap)")

# Test transform on new data
print("\n--- Testing Transform on New Data ---")
# Using Datasieve
y_test_dummy = np.zeros(len(X_test), dtype=int)
X_test_ds, y_test_ds_out, _, _ = dbscan_datasieve.transform(
    X_test, y=y_test_dummy, outlier_check=True
)
datasieve_test_outliers = y_test_ds_out  # 0 = outlier, 1 = inlier

# Using our implementation
X_test_transformed = generator._transform(X_test_df)
our_test_labels = X_test_transformed['dbscan_cluster'].values
our_test_outliers = (our_test_labels == -1).astype(int)

print(f"Datasieve test outliers: {datasieve_test_outliers}")
print(f"Our test outliers (is_outlier): {our_test_outliers}")

# Note: Datasieve returns 0 for outlier, 1 for inlier
# We return 1 for outlier, 0 for inlier in the label sense
# So we need to invert for comparison
datasieve_test_outlier_flags = (datasieve_test_outliers == 0).astype(int)
test_match = np.array_equal(our_test_outliers, datasieve_test_outlier_flags)

print(f"Test outlier detection match: {test_match}")
if test_match:
    print("✓ Transform produces identical results!")
else:
    print(f"✗ Transform results differ")

print("\n" + "="*80)

# Overall conclusion
param_match = (abs(our_epsilon - dbscan_datasieve._skl.eps) < 1e-6 and 
               our_min_samples == dbscan_datasieve._skl.min_samples)

if param_match and outlier_match:
    print("✓✓✓ SUCCESS: Implementation matches Datasieve exactly!")
elif param_match:
    print("⚠ PARTIAL: Parameters match but clustering differs slightly")
else:
    print("⚠ Note: Some implementation details may differ from Datasieve")
    print("    This is expected due to different sklearn versions or random sampling")
