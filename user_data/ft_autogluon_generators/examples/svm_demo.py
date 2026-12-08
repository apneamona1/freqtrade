"""
Comprehensive demonstration of SVMFeatureGenerator for AutoGluon.

This demo shows 6 different use cases:
1. Standalone SVM transformation with decision scores
2. AutoGluon classification with SVM features
3. Flag outliers mode
4. Binary is_outlier features
5. Manual parameter tuning (nu sensitivity analysis)
6. Comparison with DissimilarityIndex and DBSCAN

Each demo is self-contained and can be run independently.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split
import sys
import os

# Add parent directories to path for imports (works from Freqtrade user_data/)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ft_autogluon_generators import SVMFeatureGenerator

# Import AutoGluon if available
try:
    from autogluon.tabular import TabularPredictor
    AUTOGLUON_AVAILABLE = True
except ImportError:
    AUTOGLUON_AVAILABLE = False
    print("Warning: AutoGluon not installed. Some demos will be skipped.")
    print("Install with: pip install autogluon")


def demo_1_standalone_transformation():
    """
    Demo 1: Standalone SVM Transformation with Decision Scores
    
    Shows how to use SVMFeatureGenerator in standalone mode to add
    continuous decision scores as features.
    """
    print("\n" + "=" * 80)
    print("DEMO 1: Standalone SVM Transformation with Decision Scores")
    print("=" * 80)
    
    # Load iris dataset
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name='target')
    
    print(f"\nOriginal data shape: {X.shape}")
    print(f"Features: {list(X.columns)}")
    
    # Create SVM generator with decision scores
    generator = SVMFeatureGenerator(
        mode='add_feature',
        feature_type='decision_score',
        nu=0.1,  # Expect ~10% outliers
        normalize_features=True,
        random_state=42
    )
    
    # Fit and transform
    X_transformed, _ = generator.fit_transform(X, y)
    
    print(f"\nTransformed data shape: {X_transformed.shape}")
    print(f"New features: {list(X_transformed.columns)}")
    print(f"\nSVM Decision Scores (first 10 samples):")
    print(X_transformed['svm_decision_score'].head(10))
    
    # Analyze decision scores
    scores = X_transformed['svm_decision_score']
    print(f"\nDecision Score Statistics:")
    print(f"  Min: {scores.min():.4f}")
    print(f"  Max: {scores.max():.4f}")
    print(f"  Mean: {scores.mean():.4f}")
    print(f"  Std: {scores.std():.4f}")
    
    # Identify outliers (negative scores)
    outliers = scores < 0
    print(f"\nOutliers detected (negative scores): {outliers.sum()} / {len(scores)}")
    print(f"Outlier percentage: {100 * outliers.sum() / len(scores):.2f}%")
    
    if outliers.sum() > 0:
        print(f"\nOutlier decision scores:")
        print(scores[outliers].sort_values())


def demo_2_autogluon_classification():
    """
    Demo 2: AutoGluon Classification with SVM Features
    
    Demonstrates using SVMFeatureGenerator with AutoGluon's TabularPredictor
    and compares accuracy with and without SVM features.
    """
    if not AUTOGLUON_AVAILABLE:
        print("\n" + "=" * 80)
        print("DEMO 2: SKIPPED (AutoGluon not installed)")
        print("=" * 80)
        return
    
    print("\n" + "=" * 80)
    print("DEMO 2: AutoGluon Classification with SVM Decision Scores")
    print("=" * 80)
    
    # Create a more complex dataset
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        n_informative=7,
        n_redundant=2,
        n_classes=2,
        random_state=42,
        flip_y=0.1  # Add some noise
    )
    
    # Convert to DataFrame
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    X_df = pd.DataFrame(X, columns=feature_names)
    y_series = pd.Series(y, name='target')
    
    # Create train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y_series, test_size=0.3, random_state=42
    )
    
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    
    print(f"\nTraining samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    
    # ========================================================================
    # Baseline: Without SVM features
    # ========================================================================
    print("\n--- Baseline: Training without SVM features ---")
    
    predictor_baseline = TabularPredictor(
        label='target',
        eval_metric='accuracy',
        verbosity=0
    ).fit(
        train_data=train_df,
        time_limit=30,
        presets='best_quality'
    )
    
    baseline_acc = predictor_baseline.evaluate(test_df)['accuracy']
    print(f"Baseline accuracy: {baseline_acc:.4f}")
    
    # ========================================================================
    # With SVM decision scores
    # ========================================================================
    print("\n--- With SVM decision score features ---")
    
    svm_generator = SVMFeatureGenerator(
        mode='add_feature',
        feature_type='decision_score',
        nu=0.15,
        normalize_features=True,
        random_state=42
    )
    
    predictor_svm = TabularPredictor(
        label='target',
        eval_metric='accuracy',
        verbosity=0
    ).fit(
        train_data=train_df,
        time_limit=30,
        presets='best_quality',
        feature_generator=svm_generator
    )
    
    svm_acc = predictor_svm.evaluate(test_df)['accuracy']
    print(f"With SVM features accuracy: {svm_acc:.4f}")
    
    # Compare
    print(f"\n{'='*60}")
    print(f"Accuracy improvement: {svm_acc - baseline_acc:+.4f}")
    if svm_acc > baseline_acc:
        print("✓ SVM features improved accuracy!")
    elif svm_acc == baseline_acc:
        print("= SVM features maintained accuracy")
    else:
        print("⚠ SVM features decreased accuracy (may vary by dataset)")
    
    # Feature importance
    try:
        importance = predictor_svm.feature_importance(test_df)
        print(f"\nTop 5 Most Important Features:")
        print(importance.head())
        
        if 'svm_decision_score' in importance.index:
            svm_rank = importance.index.get_loc('svm_decision_score') + 1
            print(f"\nSVM decision score rank: {svm_rank} / {len(importance)}")
    except Exception as e:
        print(f"Could not compute feature importance: {e}")


def demo_3_flag_outliers_mode():
    """
    Demo 3: Flag Outliers Mode
    
    Shows the simple flag_outliers mode that adds a binary is_inlier feature.
    """
    print("\n" + "=" * 80)
    print("DEMO 3: Flag Outliers Mode")
    print("=" * 80)
    
    # Load iris dataset
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name='target')
    
    print(f"\nOriginal data shape: {X.shape}")
    
    # Create generator in flag_outliers mode
    generator = SVMFeatureGenerator(
        mode='flag_outliers',
        nu=0.12,
        normalize_features=True,
        random_state=42
    )
    
    # Transform
    X_transformed, _ = generator.fit_transform(X, y)
    
    print(f"Transformed data shape: {X_transformed.shape}")
    print(f"\nNew column: 'is_inlier' (1 = inlier, 0 = outlier)")
    
    # Analyze the flag
    is_inlier = X_transformed['is_inlier']
    inlier_count = is_inlier.sum()
    outlier_count = len(is_inlier) - inlier_count
    
    print(f"\nDistribution:")
    print(f"  Inliers: {inlier_count} ({100 * inlier_count / len(is_inlier):.2f}%)")
    print(f"  Outliers: {outlier_count} ({100 * outlier_count / len(is_inlier):.2f}%)")
    
    # Show some outlier examples
    if outlier_count > 0:
        outlier_indices = X_transformed[X_transformed['is_inlier'] == 0].index
        print(f"\nOutlier sample indices (first 10): {outlier_indices[:10].tolist()}")
        print(f"\nOutlier samples (first 3):")
        print(X.iloc[outlier_indices[:3]])


def demo_4_binary_outlier_features():
    """
    Demo 4: Binary is_outlier Features
    
    Compares decision_score vs is_outlier feature types in add_feature mode.
    """
    print("\n" + "=" * 80)
    print("DEMO 4: Binary is_outlier Features vs Decision Scores")
    print("=" * 80)
    
    # Load iris dataset
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name='target')
    
    # ========================================================================
    # Add decision scores
    # ========================================================================
    print("\n--- Decision Score Features ---")
    
    gen_scores = SVMFeatureGenerator(
        mode='add_feature',
        feature_type='decision_score',
        nu=0.1,
        random_state=42
    )
    
    X_scores, _ = gen_scores.fit_transform(X, y)
    print(f"Added feature: {X_scores.columns[-1]}")
    print(f"Feature type: Continuous")
    print(f"Value range: [{X_scores['svm_decision_score'].min():.4f}, {X_scores['svm_decision_score'].max():.4f}]")
    print(f"Sample values: {X_scores['svm_decision_score'].head(5).tolist()}")
    
    # ========================================================================
    # Add binary outlier flags
    # ========================================================================
    print("\n--- Binary Outlier Features ---")
    
    gen_binary = SVMFeatureGenerator(
        mode='add_feature',
        feature_type='is_outlier',
        nu=0.1,
        random_state=42
    )
    
    X_binary, _ = gen_binary.fit_transform(X, y)
    print(f"Added feature: {X_binary.columns[-1]}")
    print(f"Feature type: Binary (0 or 1)")
    print(f"Outlier count: {X_binary['svm_is_outlier'].sum()}")
    print(f"Sample values: {X_binary['svm_is_outlier'].head(10).tolist()}")
    
    # ========================================================================
    # Comparison
    # ========================================================================
    print("\n--- Comparison ---")
    print(f"Decision scores provide: Continuous values (more information for model)")
    print(f"Binary flags provide: Simple categorical feature (easier interpretation)")
    print(f"\nRecommendation: Use decision_score for maximum model performance")
    print(f"                Use is_outlier for interpretability and simplicity")


def demo_5_parameter_tuning():
    """
    Demo 5: Manual Parameter Tuning (nu Sensitivity)
    
    Shows how different nu values affect outlier detection.
    """
    print("\n" + "=" * 80)
    print("DEMO 5: Parameter Tuning - nu Sensitivity Analysis")
    print("=" * 80)
    
    # Load iris dataset
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name='target')
    
    # Test different nu values
    nu_values = [0.05, 0.10, 0.15, 0.20, 0.30]
    
    print(f"\nDataset size: {len(X)} samples")
    print(f"\nTesting nu values: {nu_values}")
    print(f"(nu controls the expected fraction of outliers)")
    print()
    
    results = []
    
    for nu in nu_values:
        generator = SVMFeatureGenerator(
            mode='add_feature',
            feature_type='is_outlier',
            nu=nu,
            normalize_features=True,
            random_state=42
        )
        
        X_transformed, _ = generator.fit_transform(X, y)
        outlier_count = X_transformed['svm_is_outlier'].sum()
        outlier_pct = 100 * outlier_count / len(X)
        
        results.append({
            'nu': nu,
            'outliers': outlier_count,
            'percentage': outlier_pct
        })
    
    # Display results
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    
    print(f"\n{'='*60}")
    print("Observations:")
    print("  - Higher nu → more outliers detected")
    print("  - nu acts as an upper bound on outlier fraction")
    print("  - Choose nu based on expected outlier rate in your data")
    print("\nTypical values:")
    print("  - nu = 0.05-0.10 for clean data (5-10% outliers)")
    print("  - nu = 0.10-0.20 for noisy data (10-20% outliers)")
    print("  - nu = 0.01-0.05 for very clean data (1-5% outliers)")


def demo_6_comparison_with_other_detectors():
    """
    Demo 6: Comparison with DissimilarityIndex and DBSCAN
    
    Compares SVM outlier detection with DI and DBSCAN on the same dataset.
    Shows how they provide complementary perspectives.
    """
    print("\n" + "=" * 80)
    print("DEMO 6: Comparison - SVM vs DBSCAN vs DissimilarityIndex")
    print("=" * 80)
    
    # Load iris dataset
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name='target')
    
    print(f"\nDataset: Iris ({len(X)} samples)")
    print("Comparing three outlier detection methods:\n")
    
    # ========================================================================
    # SVM Outlier Detection
    # ========================================================================
    try:
        from src.svm_feature_generator import SVMFeatureGenerator
        
        svm_gen = SVMFeatureGenerator(
            mode='add_feature',
            feature_type='is_outlier',
            nu=0.1,
            random_state=42
        )
        X_svm, _ = svm_gen.fit_transform(X, y)
        svm_outliers = set(X_svm[X_svm['svm_is_outlier'] == 1].index)
        print(f"1. SVM (nu=0.1):")
        print(f"   Method: Hyperplane separation")
        print(f"   Outliers detected: {len(svm_outliers)}")
        print(f"   Outlier indices: {sorted(list(svm_outliers))[:10]}{'...' if len(svm_outliers) > 10 else ''}")
        print()
    except Exception as e:
        print(f"SVM detection failed: {e}\n")
        svm_outliers = set()
    
    # ========================================================================
    # DBSCAN Outlier Detection
    # ========================================================================
    try:
        from src.dbscan_feature_generator import DBSCANFeatureGenerator
        
        dbscan_gen = DBSCANFeatureGenerator(
            mode='add_feature',
            feature_type='is_outlier',
            random_state=42
        )
        X_dbscan, _ = dbscan_gen.fit_transform(X, y)
        dbscan_outliers = set(X_dbscan[X_dbscan['dbscan_is_outlier'] == 1].index)
        print(f"2. DBSCAN (auto params):")
        print(f"   Method: Density-based clustering")
        print(f"   Outliers detected: {len(dbscan_outliers)}")
        print(f"   Outlier indices: {sorted(list(dbscan_outliers))[:10]}{'...' if len(dbscan_outliers) > 10 else ''}")
        print()
    except Exception as e:
        print(f"DBSCAN detection failed: {e}\n")
        dbscan_outliers = set()
    
    # ========================================================================
    # DissimilarityIndex Outlier Detection
    # ========================================================================
    try:
        from src.dissimilarity_index_generator import DissimilarityIndexFeatureGenerator
        
        di_gen = DissimilarityIndexFeatureGenerator(
            mode='add_feature',
            di_threshold=1.0
        )
        X_di, _ = di_gen.fit_transform(X, y)
        # DI uses different threshold logic, let's use top 10% as outliers
        di_scores = X_di['dissimilarity_index']
        di_threshold = di_scores.quantile(0.9)
        di_outliers = set(X_di[di_scores > di_threshold].index)
        print(f"3. DissimilarityIndex (top 10%):")
        print(f"   Method: Distance from training data")
        print(f"   Outliers detected: {len(di_outliers)}")
        print(f"   Outlier indices: {sorted(list(di_outliers))[:10]}{'...' if len(di_outliers) > 10 else ''}")
        print()
    except Exception as e:
        print(f"DI detection failed: {e}\n")
        di_outliers = set()
    
    # ========================================================================
    # Overlap Analysis
    # ========================================================================
    if svm_outliers and dbscan_outliers and di_outliers:
        print("=" * 60)
        print("Overlap Analysis:")
        print()
        
        # All three agree
        all_three = svm_outliers & dbscan_outliers & di_outliers
        print(f"Detected by all three methods: {len(all_three)}")
        if all_three:
            print(f"  Indices: {sorted(list(all_three))}")
        print()
        
        # Pairwise overlaps
        svm_dbscan = svm_outliers & dbscan_outliers
        svm_di = svm_outliers & di_outliers
        dbscan_di = dbscan_outliers & di_outliers
        
        print(f"Detected by SVM + DBSCAN: {len(svm_dbscan)}")
        print(f"Detected by SVM + DI: {len(svm_di)}")
        print(f"Detected by DBSCAN + DI: {len(dbscan_di)}")
        print()
        
        # Unique to each method
        svm_only = svm_outliers - dbscan_outliers - di_outliers
        dbscan_only = dbscan_outliers - svm_outliers - di_outliers
        di_only = di_outliers - svm_outliers - dbscan_outliers
        
        print(f"Unique to SVM: {len(svm_only)}")
        print(f"Unique to DBSCAN: {len(dbscan_only)}")
        print(f"Unique to DI: {len(di_only)}")
        print()
        
        print("=" * 60)
        print("Insights:")
        print("  - Each method captures different types of outliers")
        print("  - High overlap → strong consensus on outliers")
        print("  - Unique detections → complementary perspectives")
        print("  - Ensemble approach: Use all three for robust detection!")
        print()
        print("Ensemble Strategy:")
        print("  - Majority voting: Outlier if ≥2 methods agree")
        print("  - Union: Outlier if ANY method flags it (conservative)")
        print("  - Intersection: Outlier if ALL methods agree (strict)")


def main():
    """Run all demos."""
    print("\n" + "=" * 80)
    print("SVM FEATURE GENERATOR - COMPREHENSIVE DEMO SUITE")
    print("=" * 80)
    print("\nThis demo suite shows 6 different use cases:")
    print("1. Standalone transformation with decision scores")
    print("2. AutoGluon classification integration")
    print("3. Flag outliers mode")
    print("4. Binary is_outlier features")
    print("5. Parameter tuning (nu sensitivity)")
    print("6. Comparison with DI and DBSCAN")
    
    # Run all demos
    demo_1_standalone_transformation()
    demo_2_autogluon_classification()
    demo_3_flag_outliers_mode()
    demo_4_binary_outlier_features()
    demo_5_parameter_tuning()
    demo_6_comparison_with_other_detectors()
    
    print("\n" + "=" * 80)
    print("DEMO SUITE COMPLETE!")
    print("=" * 80)
    print("\nKey Takeaways:")
    print("✓ SVM provides continuous decision scores (most informative)")
    print("✓ Three operating modes for flexible integration")
    print("✓ nu parameter controls outlier fraction")
    print("✓ Complements DBSCAN and DI for ensemble detection")
    print("✓ Recommended: add_feature mode with decision_score for AutoGluon")
    print()


if __name__ == "__main__":
    main()
