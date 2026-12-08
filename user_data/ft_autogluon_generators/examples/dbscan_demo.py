"""
DBSCAN Feature Generator Demo Suite
Demonstrates density-based outlier detection using DBSCAN clustering
Based on the Datasieve library approach
"""
import sys
import os

# Add parent directories to path for imports (works from Freqtrade user_data/)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from autogluon.tabular import TabularPredictor
from ft_autogluon_generators import DBSCANFeatureGenerator


def create_dataset_with_outliers(n_samples=800, n_outliers=80, n_features=10):
    """
    Create a classification dataset with deliberate outliers.
    
    Parameters
    ----------
    n_samples : int
        Total number of samples
    n_outliers : int
        Number of outlier samples to add
    n_features : int
        Number of features
    
    Returns
    -------
    pd.DataFrame
        Dataset with features and target
    """
    # Create main dataset with clear clusters
    X, y = make_classification(
        n_samples=n_samples - n_outliers,
        n_features=n_features,
        n_informative=int(n_features * 0.7),
        n_redundant=0,
        n_clusters_per_class=2,
        flip_y=0.01,
        random_state=42
    )
    
    # Add outliers (far from main clusters)
    outliers_X = np.random.uniform(
        low=X.min(axis=0) - 3 * X.std(axis=0),
        high=X.max(axis=0) + 3 * X.std(axis=0),
        size=(n_outliers, n_features)
    )
    outliers_y = np.random.randint(0, 2, size=n_outliers)
    
    # Combine
    X_full = np.vstack([X, outliers_X])
    y_full = np.concatenate([y, outliers_y])
    
    # Create DataFrame
    feature_cols = [f'feature_{i}' for i in range(n_features)]
    df = pd.DataFrame(X_full, columns=feature_cols)
    df['target'] = y_full
    
    return df


def demo_mode_add_feature_cluster():
    """Demo Mode 1: Add cluster ID as feature"""
    print("\n" + "="*80)
    print("DEMO 1: ADD_FEATURE MODE - Cluster ID")
    print("="*80)
    
    df = create_dataset_with_outliers(n_samples=1000, n_outliers=100)
    train_df = df.iloc[:800]
    test_df = df.iloc[800:]
    
    print(f"Training data: {len(train_df)} samples")
    print(f"Test data: {len(test_df)} samples")
    
    generator = DBSCANFeatureGenerator(
        mode='add_feature',
        feature_type='cluster_id',
        auto_epsilon=True,
        auto_min_samples=True,
        verbosity=3
    )
    
    print("\n--- Training with DBSCAN cluster features ---")
    predictor = TabularPredictor(
        label='target',
        verbosity=2
    ).fit(
        train_data=train_df,
        feature_generator=generator,
        time_limit=60,
        presets='medium_quality'
    )
    
    print("\n--- Evaluating ---")
    performance = predictor.evaluate(test_df)
    print(f"Test performance: {performance}")
    
    print("\n--- DBSCAN Statistics ---")
    stats = generator.get_dbscan_statistics()
    for key, value in stats.items():
        print(f"{key}: {value}")


def demo_mode_flag_outliers():
    """Demo Mode 2: Flag outliers as binary feature"""
    print("\n" + "="*80)
    print("DEMO 2: FLAG_OUTLIERS MODE - Binary Outlier Indicator")
    print("="*80)
    
    df = create_dataset_with_outliers(n_samples=1000, n_outliers=100)
    train_df = df.iloc[:800]
    test_df = df.iloc[800:]
    
    generator = DBSCANFeatureGenerator(
        mode='flag_outliers',
        auto_epsilon=True,
        min_samples_fraction=0.2,  # 20% of data
        verbosity=3
    )
    
    print("\n--- Training with outlier flags ---")
    predictor = TabularPredictor(
        label='target',
        verbosity=2
    ).fit(
        train_data=train_df,
        feature_generator=generator,
        time_limit=60,
        presets='medium_quality'
    )
    
    print("\n--- Evaluating ---")
    performance = predictor.evaluate(test_df)
    print(f"Test performance: {performance}")
    
    print("\n--- DBSCAN Statistics ---")
    stats = generator.get_dbscan_statistics()
    for key, value in stats.items():
        print(f"{key}: {value}")


def demo_mode_add_feature_outlier_flag():
    """Demo Mode 1 with is_outlier feature type"""
    print("\n" + "="*80)
    print("DEMO 3: ADD_FEATURE MODE - Is Outlier Flag")
    print("="*80)
    
    df = create_dataset_with_outliers(n_samples=1000, n_outliers=100)
    train_df = df.iloc[:800]
    test_df = df.iloc[800:]
    
    generator = DBSCANFeatureGenerator(
        mode='add_feature',
        feature_type='is_outlier',
        auto_epsilon=True,
        verbosity=3
    )
    
    print("\n--- Training with is_outlier feature ---")
    predictor = TabularPredictor(
        label='target',
        verbosity=2
    ).fit(
        train_data=train_df,
        feature_generator=generator,
        time_limit=60,
        presets='medium_quality'
    )
    
    print("\n--- Evaluating ---")
    performance = predictor.evaluate(test_df)
    print(f"Test performance: {performance}")


def demo_standalone_usage():
    """Demo 4: Standalone transformation without AutoGluon"""
    print("\n" + "="*80)
    print("DEMO 4: STANDALONE USAGE - Direct Transform")
    print("="*80)
    
    df = create_dataset_with_outliers(n_samples=500, n_outliers=50)
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Split
    X_train, y_train = X.iloc[:400], y.iloc[:400]
    X_test = X.iloc[400:]
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Create generator
    generator = DBSCANFeatureGenerator(
        mode='add_feature',
        feature_type='cluster_id',
        auto_epsilon=True,
        normalize_features=True,
        verbosity=3
    )
    
    print("\n--- Fit and transform training data ---")
    X_train_transformed, _ = generator._fit_transform(X_train, y_train)
    print(f"Original shape: {X_train.shape}")
    print(f"Transformed shape: {X_train_transformed.shape}")
    print(f"New features: {[c for c in X_train_transformed.columns if c not in X_train.columns]}")
    
    print("\n--- Transform test data ---")
    X_test_transformed = generator._transform(X_test)
    print(f"Test transformed shape: {X_test_transformed.shape}")
    
    print("\n--- DBSCAN Statistics ---")
    stats = generator.get_dbscan_statistics()
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    print("\n--- Cluster Distribution ---")
    cluster_counts = X_train_transformed['dbscan_cluster'].value_counts().sort_index()
    print("Training data cluster distribution:")
    for cluster_id, count in cluster_counts.items():
        label = "Outliers" if cluster_id == -1 else f"Cluster {cluster_id}"
        print(f"  {label}: {count} samples ({count/len(X_train)*100:.1f}%)")
    
    print("\nTest data cluster distribution:")
    test_cluster_counts = X_test_transformed['dbscan_cluster'].value_counts().sort_index()
    for cluster_id, count in test_cluster_counts.items():
        label = "Outliers" if cluster_id == -1 else f"Cluster {cluster_id}"
        print(f"  {label}: {count} samples ({count/len(X_test)*100:.1f}%)")


def demo_manual_parameters():
    """Demo 5: Manual epsilon and min_samples"""
    print("\n" + "="*80)
    print("DEMO 5: MANUAL PARAMETERS - User-specified epsilon and min_samples")
    print("="*80)
    
    df = create_dataset_with_outliers(n_samples=500, n_outliers=50)
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, y_train = X.iloc[:400], y.iloc[:400]
    X_test = X.iloc[400:]
    
    # Manual parameters
    generator = DBSCANFeatureGenerator(
        mode='add_feature',
        feature_type='cluster_id',
        auto_epsilon=False,
        epsilon=1.5,  # Manual epsilon
        auto_min_samples=False,
        min_samples=15,  # Manual min_samples
        normalize_features=True,
        verbosity=3
    )
    
    print("\n--- Using manual epsilon=1.5, min_samples=15 ---")
    X_train_transformed, _ = generator._fit_transform(X_train, y_train)
    
    print("\n--- DBSCAN Statistics ---")
    stats = generator.get_dbscan_statistics()
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    print("\n--- Cluster Distribution ---")
    cluster_counts = X_train_transformed['dbscan_cluster'].value_counts().sort_index()
    for cluster_id, count in cluster_counts.items():
        label = "Outliers" if cluster_id == -1 else f"Cluster {cluster_id}"
        print(f"  {label}: {count} samples")


def demo_comparison_with_di():
    """Demo 6: Compare DBSCAN with DissimilarityIndex"""
    print("\n" + "="*80)
    print("DEMO 6: COMPARISON - DBSCAN vs DissimilarityIndex")
    print("="*80)
    
    from src.dissimilarity_index_generator import DissimilarityIndexFeatureGenerator
    
    df = create_dataset_with_outliers(n_samples=800, n_outliers=80)
    train_df = df.iloc[:700]
    test_df = df.iloc[700:]
    
    print(f"Dataset: {len(train_df)} train, {len(test_df)} test")
    
    # Test with DBSCAN
    print("\n--- Training with DBSCAN features ---")
    dbscan_gen = DBSCANFeatureGenerator(
        mode='add_feature',
        feature_type='cluster_id',
        verbosity=2
    )
    
    dbscan_predictor = TabularPredictor(
        label='target',
        path='AutogluonModels/dbscan',
        verbosity=1
    ).fit(
        train_data=train_df,
        feature_generator=dbscan_gen,
        time_limit=40,
        presets='medium_quality'
    )
    
    dbscan_perf = dbscan_predictor.evaluate(test_df)
    print(f"DBSCAN Accuracy: {dbscan_perf['accuracy']:.4f}")
    
    # Test with DissimilarityIndex
    print("\n--- Training with DissimilarityIndex features ---")
    di_gen = DissimilarityIndexFeatureGenerator(
        mode='add_feature',
        verbosity=2
    )
    
    di_predictor = TabularPredictor(
        label='target',
        path='AutogluonModels/di',
        verbosity=1
    ).fit(
        train_data=train_df,
        feature_generator=di_gen,
        time_limit=40,
        presets='medium_quality'
    )
    
    di_perf = di_predictor.evaluate(test_df)
    print(f"DissimilarityIndex Accuracy: {di_perf['accuracy']:.4f}")
    
    print("\n--- Comparison ---")
    print(f"DBSCAN Accuracy:           {dbscan_perf['accuracy']:.4f}")
    print(f"DissimilarityIndex Accuracy: {di_perf['accuracy']:.4f}")
    print(f"Difference:                  {abs(dbscan_perf['accuracy'] - di_perf['accuracy']):.4f}")
    
    print("\nBoth approaches complement each other:")
    print("- DBSCAN: Density-based, identifies clusters")
    print("- DI: Distance-based, measures deviation from training data")


if __name__ == '__main__':
    print("DBSCAN Feature Generator Demo Suite")
    print("Demonstrates density-based outlier detection using DBSCAN clustering")
    print("Based on the Datasieve library approach")
    print("="*80)
    
    # Run demos
    demo_standalone_usage()
    demo_mode_add_feature_cluster()
    demo_mode_flag_outliers()
    demo_mode_add_feature_outlier_flag()
    demo_manual_parameters()
    demo_comparison_with_di()
    
    print("\n" + "="*80)
    print("All demos completed successfully!")
    print("="*80)
