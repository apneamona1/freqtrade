"""
Dissimilarity Index Feature Generator Demo
Demonstrates outlier detection and uncertainty quantification using DI.
"""
import sys
import os

# Add parent directories to path for imports (works from Freqtrade user_data/)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification, make_blobs
from autogluon.tabular import TabularPredictor
from autogluon.features.generators import PipelineFeatureGenerator

from ft_autogluon_generators import DissimilarityIndexFeatureGenerator, SklearnFeatureGenerator


def create_dataset_with_outliers(n_samples=1000, n_outliers=50, random_state=42):
    """
    Create a synthetic dataset with known outliers for testing.
    """
    np.random.seed(random_state)
    
    X_normal, y_normal = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=8,
        n_redundant=2,
        random_state=random_state
    )
    
    X_outliers = np.random.uniform(
        low=X_normal.min(axis=0) * 3,
        high=X_normal.max(axis=0) * 3,
        size=(n_outliers, X_normal.shape[1])
    )
    y_outliers = np.random.randint(0, 2, size=n_outliers)
    
    X = np.vstack([X_normal, X_outliers])
    y = np.concatenate([y_normal, y_outliers])
    
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    X, y = X[indices], y[indices]
    
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    return df


def demo_mode_add_feature():
    """Demo Mode 1: Add DI as a feature for models to learn from"""
    print("\n" + "="*80)
    print("DEMO 1: ADD_FEATURE MODE - DI as Uncertainty Feature")
    print("="*80)
    
    df = create_dataset_with_outliers(n_samples=800, n_outliers=50)
    train_df = df.iloc[:700]
    test_df = df.iloc[700:]
    
    print(f"Training data: {len(train_df)} samples")
    print(f"Test data: {len(test_df)} samples")
    
    generator = DissimilarityIndexFeatureGenerator(
        mode='add_feature',
        di_threshold=1.0,
        normalize_features=True,
        distance_metric='euclidean',
        verbosity=3
    )
    
    print("\n--- Training with DI feature ---")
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
    
    print("\n--- Examining DI values ---")
    train_transformed = generator.fit_transform(
        train_df.drop('target', axis=1),
        train_df['target']
    )
    if isinstance(train_transformed, tuple):
        train_transformed = train_transformed[0]
    
    di_stats = {
        'mean': train_transformed['dissimilarity_index'].mean(),
        'std': train_transformed['dissimilarity_index'].std(),
        'min': train_transformed['dissimilarity_index'].min(),
        'max': train_transformed['dissimilarity_index'].max(),
        'outliers_ratio': (train_transformed['dissimilarity_index'] >= 1.0).mean()
    }
    print(f"DI Statistics: {di_stats}")


def demo_mode_flag_outliers():
    """Demo Mode 2: Flag outliers as binary feature"""
    print("\n" + "="*80)
    print("DEMO 2: FLAG_OUTLIERS MODE - Binary Outlier Indicator")
    print("="*80)
    
    df = create_dataset_with_outliers(n_samples=800, n_outliers=50)
    train_df = df.iloc[:700]
    test_df = df.iloc[700:]
    
    generator = DissimilarityIndexFeatureGenerator(
        mode='flag_outliers',
        di_threshold=1.5,
        normalize_features=True,
        verbosity=3
    )
    
    print("\n--- Training with outlier flags ---")
    predictor = TabularPredictor(
        label='target',
        verbosity=2
    ).fit(
        train_data=train_df,
        feature_generator=generator,
        time_limit=60
    )
    
    print("\n--- Evaluating ---")
    performance = predictor.evaluate(test_df)
    print(f"Test performance: {performance}")


def demo_mode_remove_outliers():
    """Demo Mode 3: Actually remove outlier rows"""
    print("\n" + "="*80)
    print("DEMO 3: REMOVE_OUTLIERS MODE - Filter Outlier Samples")
    print("="*80)
    
    df = create_dataset_with_outliers(n_samples=800, n_outliers=100)
    train_df = df.iloc[:700]
    test_df = df.iloc[700:]
    
    print(f"Original training data: {len(train_df)} samples")
    
    generator = DissimilarityIndexFeatureGenerator(
        mode='remove_outliers',
        di_threshold=1.2,
        min_samples_after_removal=500,
        normalize_features=True,
        verbosity=3
    )
    
    print("\n--- Training with outlier removal ---")
    predictor = TabularPredictor(
        label='target',
        verbosity=2
    ).fit(
        train_data=train_df,
        feature_generator=generator,
        time_limit=60
    )
    
    print("\n--- Evaluating ---")
    performance = predictor.evaluate(test_df)
    print(f"Test performance: {performance}")


def demo_distance_metrics():
    """Compare different distance metrics"""
    print("\n" + "="*80)
    print("DEMO 4: DISTANCE METRIC COMPARISON")
    print("="*80)
    
    df = create_dataset_with_outliers(n_samples=500, n_outliers=30)
    X = df.drop('target', axis=1)
    y = df['target']
    
    metrics = ['euclidean', 'manhattan', 'cosine']
    
    for metric in metrics:
        print(f"\n--- Distance Metric: {metric} ---")
        generator = DissimilarityIndexFeatureGenerator(
            mode='add_feature',
            distance_metric=metric,
            normalize_features=True,
            verbosity=2
        )
        
        X_transformed = generator.fit_transform(X, y)
        if isinstance(X_transformed, tuple):
            X_transformed = X_transformed[0]
        
        di_values = X_transformed['dissimilarity_index']
        print(f"DI range: [{di_values.min():.3f}, {di_values.max():.3f}]")
        print(f"DI mean: {di_values.mean():.3f}, std: {di_values.std():.3f}")
        print(f"Outliers (DI > 1.0): {(di_values > 1.0).sum()}/{len(di_values)}")


def demo_combined_pipeline():
    """Combine DI with Sklearn transformations"""
    print("\n" + "="*80)
    print("DEMO 5: COMBINED PIPELINE - DI + PCA + Transforms")
    print("="*80)
    
    df = create_dataset_with_outliers(n_samples=600, n_outliers=40)
    train_df = df.iloc[:500]
    test_df = df.iloc[500:]
    
    sklearn_gen = SklearnFeatureGenerator(
        enable_pca=True,
        pca_n_components=6,
        enable_quantile_transform=True,
        verbosity=3
    )
    
    di_gen = DissimilarityIndexFeatureGenerator(
        mode='add_feature',
        di_threshold=1.0,
        normalize_features=False,
        verbosity=3
    )
    
    combined_pipeline = PipelineFeatureGenerator(
        generators=[
            [sklearn_gen],
            [di_gen],
        ],
        verbosity=3
    )
    
    print("\n--- Training with combined pipeline ---")
    print("Pipeline: QuantileTransform -> PCA -> DissimilarityIndex")
    
    predictor = TabularPredictor(
        label='target',
        verbosity=2
    ).fit(
        train_data=train_df,
        feature_generator=combined_pipeline,
        time_limit=60
    )
    
    print("\n--- Evaluating ---")
    performance = predictor.evaluate(test_df)
    print(f"Test performance: {performance}")


def demo_standalone_usage():
    """Use DI generator standalone without TabularPredictor"""
    print("\n" + "="*80)
    print("DEMO 6: STANDALONE USAGE - Direct Transform")
    print("="*80)
    
    df = create_dataset_with_outliers(n_samples=300, n_outliers=30)
    
    X_train = df.iloc[:250].drop('target', axis=1)
    y_train = df.iloc[:250]['target']
    X_test = df.iloc[250:].drop('target', axis=1)
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    generator = DissimilarityIndexFeatureGenerator(
        mode='add_feature',
        di_threshold=1.0,
        max_training_samples=200,
        verbosity=3
    )
    
    print("\n--- Fit and transform training data ---")
    X_train_transformed = generator.fit_transform(X_train, y_train)
    if isinstance(X_train_transformed, tuple):
        X_train_transformed = X_train_transformed[0]
    
    print(f"Original shape: {X_train.shape}")
    print(f"Transformed shape: {X_train_transformed.shape}")
    print(f"New features: {[col for col in X_train_transformed.columns if col not in X_train.columns]}")
    
    print("\n--- Transform test data ---")
    X_test_transformed = generator.transform(X_test)
    print(f"Test transformed shape: {X_test_transformed.shape}")
    
    print("\n--- DI Statistics ---")
    stats = generator.get_di_statistics()
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    print("\n--- Training DI distribution ---")
    train_di = X_train_transformed['dissimilarity_index']
    print(f"Min: {train_di.min():.3f}")
    print(f"25%: {train_di.quantile(0.25):.3f}")
    print(f"50%: {train_di.quantile(0.50):.3f}")
    print(f"75%: {train_di.quantile(0.75):.3f}")
    print(f"Max: {train_di.max():.3f}")
    
    print("\n--- Test DI distribution ---")
    test_di = X_test_transformed['dissimilarity_index']
    print(f"Min: {test_di.min():.3f}")
    print(f"25%: {test_di.quantile(0.25):.3f}")
    print(f"50%: {test_di.quantile(0.50):.3f}")
    print(f"75%: {test_di.quantile(0.75):.3f}")
    print(f"Max: {test_di.max():.3f}")


def demo_comparison_with_datasieve():
    """Compare with original Datasieve implementation"""
    print("\n" + "="*80)
    print("DEMO 7: COMPARISON WITH DATASIEVE LIBRARY")
    print("="*80)
    
    try:
        from datasieve.transforms import DissimilarityIndex as DatasieveDI
        from datasieve.pipeline import Pipeline as DatasievePipeline
        
        df = create_dataset_with_outliers(n_samples=400, n_outliers=40)
        X = df.drop('target', axis=1).values
        y = df['target'].values
        
        print("\n--- Original Datasieve Implementation ---")
        datasieve_di = DatasieveDI(di_threshold=1.0, n_jobs=1)
        X_ds, y_ds, _, _ = datasieve_di.fit_transform(X, y)
        print(f"Datasieve: {len(X)} -> {len(X_ds)} samples (removed {len(X) - len(X_ds)})")
        
        print("\n--- AutoGluon Implementation (remove_outliers mode) ---")
        df_copy = df.copy()
        generator = DissimilarityIndexFeatureGenerator(
            mode='remove_outliers',
            di_threshold=1.0,
            min_samples_after_removal=10,
            verbosity=3
        )
        
        X_ag_transformed = generator.fit_transform(
            df_copy.drop('target', axis=1),
            df_copy['target']
        )
        if isinstance(X_ag_transformed, tuple):
            X_ag = X_ag_transformed[0]
        else:
            X_ag = X_ag_transformed
        
        print(f"AutoGluon: {len(df)} -> {len(X_ag)} samples (removed {len(df) - len(X_ag)})")
        
        print("\n--- AutoGluon Implementation (add_feature mode) ---")
        generator_add = DissimilarityIndexFeatureGenerator(
            mode='add_feature',
            verbosity=2
        )
        X_with_di = generator_add.fit_transform(
            df.drop('target', axis=1),
            df['target']
        )
        if isinstance(X_with_di, tuple):
            X_with_di = X_with_di[0]
        
        print(f"Added 'dissimilarity_index' column: {X_with_di.shape}")
        print(f"DI values range: [{X_with_di['dissimilarity_index'].min():.3f}, "
              f"{X_with_di['dissimilarity_index'].max():.3f}]")
        
        print("\n✓ Both implementations work correctly!")
        print("Datasieve: Removes outliers by default")
        print("AutoGluon: Flexible modes - add feature, flag, or remove")
        
    except ImportError:
        print("Datasieve library not found - skipping comparison")
        print("Install with: pip install datasieve")


if __name__ == "__main__":
    print("DissimilarityIndex Feature Generator Demo Suite")
    print("Demonstrates outlier detection and uncertainty quantification")
    print("Based on the Datasieve library approach used in FreqAI\n")
    
    demo_standalone_usage()
    
    demo_mode_add_feature()
    
    demo_mode_flag_outliers()
    
    demo_mode_remove_outliers()
    
    demo_distance_metrics()
    
    demo_combined_pipeline()
    
    demo_comparison_with_datasieve()
    
    print("\n" + "="*80)
    print("All demos completed successfully!")
    print("="*80)
