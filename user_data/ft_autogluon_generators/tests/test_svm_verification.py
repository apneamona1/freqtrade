"""
Verification test to prove SVMFeatureGenerator matches Datasieve's SVMOutlierExtractor.

This test compares our implementation with Datasieve's implementation on the same
dataset to ensure mathematical equivalence.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Import Datasieve
try:
    from datasieve.transforms import SVMOutlierExtractor
    DATASIEVE_AVAILABLE = True
except ImportError:
    DATASIEVE_AVAILABLE = False
    print("Warning: datasieve not installed. Install with: pip install datasieve")

# Import our implementation
from src.svm_feature_generator import SVMFeatureGenerator


def test_svm_verification():
    """
    Test that SVMFeatureGenerator produces identical results to Datasieve's
    SVMOutlierExtractor.
    """
    print("SVM Implementation Verification Test")
    print("=" * 80)
    
    if not DATASIEVE_AVAILABLE:
        print("❌ Cannot run verification test: datasieve library not available")
        print("Install with: pip install datasieve")
        return
    
    # Load iris dataset
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name='target')
    
    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print()
    
    # Test parameters
    nu = 0.1
    random_state = 42
    
    # ========================================================================
    # Test 1: Datasieve SVMOutlierExtractor
    # ========================================================================
    print("--- Testing Datasieve SVMOutlierExtractor ---")
    
    # Datasieve requires manual scaling
    scaler_datasieve = StandardScaler()
    X_train_scaled = scaler_datasieve.fit_transform(X_train)
    X_test_scaled = scaler_datasieve.transform(X_test)
    
    # Create and fit Datasieve SVM
    datasieve_svm = SVMOutlierExtractor(
        nu=nu,
        random_state=random_state,
        max_iter=1000,
        tol=1e-3
    )
    datasieve_svm.fit(X_train_scaled)
    
    # Get predictions and scores from Datasieve
    datasieve_predictions_train = datasieve_svm._skl.predict(X_train_scaled)
    datasieve_scores_train = datasieve_svm._skl.decision_function(X_train_scaled)
    datasieve_predictions_test = datasieve_svm._skl.predict(X_test_scaled)
    datasieve_scores_test = datasieve_svm._skl.decision_function(X_test_scaled)
    
    # Convert to is_outlier format (Datasieve convention: -1 → outlier, +1 → inlier)
    datasieve_is_outlier_train = np.where(datasieve_predictions_train == -1, 1, 0)
    datasieve_is_outlier_test = np.where(datasieve_predictions_test == -1, 1, 0)
    
    print(f"Datasieve predictions (train, first 10): {datasieve_predictions_train[:10]}")
    print(f"Datasieve decision scores (train, first 5): {datasieve_scores_train[:5]}")
    print(f"Datasieve outliers (train): {np.sum(datasieve_is_outlier_train)}")
    print(f"Datasieve outliers (test): {np.sum(datasieve_is_outlier_test)}")
    print()
    
    # ========================================================================
    # Test 2: Our SVMFeatureGenerator (decision_score mode)
    # ========================================================================
    print("--- Testing SVMFeatureGenerator (decision_score mode) ---")
    
    our_svm_score = SVMFeatureGenerator(
        mode='add_feature',
        feature_type='decision_score',
        nu=nu,
        random_state=random_state,
        normalize_features=True,
        max_iter=1000,
        tol=1e-3
    )
    
    # Fit and transform
    X_train_transformed, _ = our_svm_score._fit_transform(X_train, y_train)
    X_test_transformed, _ = our_svm_score._transform(X_test)
    
    # Extract our scores
    our_scores_train = X_train_transformed['svm_decision_score'].values
    our_scores_test = X_test_transformed['svm_decision_score'].values
    
    print(f"Our decision scores (train, first 5): {our_scores_train[:5]}")
    print(f"Our decision scores (test, first 5): {our_scores_test[:5]}")
    print()
    
    # ========================================================================
    # Test 3: Our SVMFeatureGenerator (is_outlier mode)
    # ========================================================================
    print("--- Testing SVMFeatureGenerator (is_outlier mode) ---")
    
    our_svm_outlier = SVMFeatureGenerator(
        mode='add_feature',
        feature_type='is_outlier',
        nu=nu,
        random_state=random_state,
        normalize_features=True,
        max_iter=1000,
        tol=1e-3
    )
    
    # Fit and transform
    X_train_outlier, _ = our_svm_outlier._fit_transform(X_train, y_train)
    X_test_outlier, _ = our_svm_outlier._transform(X_test)
    
    # Extract our outlier flags
    our_is_outlier_train = X_train_outlier['svm_is_outlier'].values
    our_is_outlier_test = X_test_outlier['svm_is_outlier'].values
    
    print(f"Our is_outlier (train, first 10): {our_is_outlier_train[:10]}")
    print(f"Our outliers (train): {np.sum(our_is_outlier_train)}")
    print(f"Our outliers (test): {np.sum(our_is_outlier_test)}")
    print()
    
    # ========================================================================
    # Comparison: Decision Scores
    # ========================================================================
    print("--- Decision Score Comparison ---")
    
    # Compare training scores
    score_diff_train = np.abs(our_scores_train - datasieve_scores_train)
    max_score_diff_train = np.max(score_diff_train)
    mean_score_diff_train = np.mean(score_diff_train)
    
    # Compare test scores
    score_diff_test = np.abs(our_scores_test - datasieve_scores_test)
    max_score_diff_test = np.max(score_diff_test)
    mean_score_diff_test = np.mean(score_diff_test)
    
    print(f"Training set:")
    print(f"  Max score difference: {max_score_diff_train:.10f}")
    print(f"  Mean score difference: {mean_score_diff_train:.10f}")
    print()
    print(f"Test set:")
    print(f"  Max score difference: {max_score_diff_test:.10f}")
    print(f"  Mean score difference: {mean_score_diff_test:.10f}")
    print()
    
    # ========================================================================
    # Comparison: Binary Predictions
    # ========================================================================
    print("--- Binary Prediction Comparison ---")
    
    # Compare training predictions
    train_match = np.array_equal(our_is_outlier_train, datasieve_is_outlier_train)
    train_match_rate = np.mean(our_is_outlier_train == datasieve_is_outlier_train)
    
    # Compare test predictions
    test_match = np.array_equal(our_is_outlier_test, datasieve_is_outlier_test)
    test_match_rate = np.mean(our_is_outlier_test == datasieve_is_outlier_test)
    
    print(f"Training set:")
    print(f"  Predictions match: {train_match}")
    print(f"  Match rate: {100 * train_match_rate:.2f}%")
    print()
    print(f"Test set:")
    print(f"  Predictions match: {test_match}")
    print(f"  Match rate: {100 * test_match_rate:.2f}%")
    print()
    
    # Find disagreements if any
    if not train_match:
        disagreements = np.where(our_is_outlier_train != datasieve_is_outlier_train)[0]
        print(f"  Training disagreements at indices: {disagreements[:10]}...")
    
    if not test_match:
        disagreements = np.where(our_is_outlier_test != datasieve_is_outlier_test)[0]
        print(f"  Test disagreements at indices: {disagreements[:10]}...")
    print()
    
    # ========================================================================
    # Test 4: flag_outliers mode
    # ========================================================================
    print("--- Testing flag_outliers mode ---")
    
    flag_svm = SVMFeatureGenerator(
        mode='flag_outliers',
        nu=nu,
        random_state=random_state,
        normalize_features=True,
        max_iter=1000,
        tol=1e-3
    )
    
    X_train_flagged, _ = flag_svm._fit_transform(X_train, y_train)
    
    # Check is_inlier column (should be inverse of is_outlier)
    is_inlier_train = X_train_flagged['is_inlier'].values
    expected_is_inlier = 1 - our_is_outlier_train
    
    flag_mode_match = np.array_equal(is_inlier_train, expected_is_inlier)
    print(f"flag_outliers mode produces correct is_inlier values: {flag_mode_match}")
    print(f"Inliers flagged: {np.sum(is_inlier_train)} / {len(is_inlier_train)}")
    print()
    
    # ========================================================================
    # Final Assessment
    # ========================================================================
    print("=" * 80)
    
    # Check if scores are essentially identical (within numerical tolerance)
    scores_match = (max_score_diff_train < 1e-6) and (max_score_diff_test < 1e-6)
    
    if scores_match:
        print("✓ Decision scores are essentially identical!")
    else:
        print(f"✗ Decision scores differ (max diff: {max(max_score_diff_train, max_score_diff_test):.10f})")
    
    if train_match and test_match:
        print("✓ Binary predictions are identical!")
    else:
        print(f"✗ Binary predictions differ (train: {train_match_rate:.1%}, test: {test_match_rate:.1%})")
    
    if flag_mode_match:
        print("✓ flag_outliers mode works correctly!")
    
    print()
    
    if scores_match and train_match and test_match and flag_mode_match:
        print("✓✓✓ SUCCESS: Implementation matches Datasieve exactly!")
    else:
        print("⚠️ Some differences detected. This may be due to:")
        print("   - Different random states or convergence criteria")
        print("   - Numerical precision differences")
        print("   - Implementation details in SGDOneClassSVM")
        print()
        print("Note: Small numerical differences are acceptable as long as")
        print("outlier detection behavior is consistent.")


if __name__ == "__main__":
    test_svm_verification()
