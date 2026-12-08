"""
Demo script showing how to integrate SklearnFeatureGenerator with AutoGluon
"""
import sys
import os

# Add parent directories to path for imports (works from Freqtrade user_data/)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification, make_regression
from autogluon.tabular import TabularPredictor
from autogluon.features.generators import PipelineFeatureGenerator

from ft_autogluon_generators import SklearnFeatureGenerator


def demo_classification():
    """Demo with classification dataset"""
    print("\n" + "="*80)
    print("CLASSIFICATION DEMO")
    print("="*80)
    
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        random_state=42
    )
    
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    train_df = df.iloc[:800]
    test_df = df.iloc[800:]
    
    print(f"Training data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")
    
    sklearn_generator = SklearnFeatureGenerator(
        enable_polynomial=True,
        polynomial_degree=2,
        polynomial_interaction_only=True,
        enable_power_transform=True,
        enable_select_k_best=True,
        select_k=30,
        verbosity=3
    )
    
    print("\n--- Training AutoGluon with SklearnFeatureGenerator ---")
    predictor = TabularPredictor(
        label='target',
        eval_metric='accuracy',
        verbosity=2
    ).fit(
        train_data=train_df,
        feature_generator=sklearn_generator,
        time_limit=60,
        presets='medium_quality'
    )
    
    print("\n--- Evaluating on test set ---")
    performance = predictor.evaluate(test_df)
    print(f"Test accuracy: {performance}")
    
    print("\n--- Feature importance ---")
    importance = predictor.feature_importance(test_df)
    print(importance.head(15))


def demo_regression():
    """Demo with regression dataset"""
    print("\n" + "="*80)
    print("REGRESSION DEMO")
    print("="*80)
    
    X, y = make_regression(
        n_samples=1000,
        n_features=15,
        n_informative=10,
        noise=0.1,
        random_state=42
    )
    
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    train_df = df.iloc[:800]
    test_df = df.iloc[800:]
    
    print(f"Training data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")
    
    sklearn_generator = SklearnFeatureGenerator(
        enable_pca=True,
        pca_n_components=0.95,
        enable_quantile_transform=True,
        enable_log_transform=True,
        verbosity=3
    )
    
    print("\n--- Training AutoGluon with SklearnFeatureGenerator ---")
    predictor = TabularPredictor(
        label='target',
        eval_metric='r2',
        verbosity=2
    ).fit(
        train_data=train_df,
        feature_generator=sklearn_generator,
        time_limit=60,
        presets='medium_quality'
    )
    
    print("\n--- Evaluating on test set ---")
    performance = predictor.evaluate(test_df)
    print(f"Test R2 score: {performance}")


def demo_custom_pipeline():
    """Demo with custom feature generation pipeline"""
    print("\n" + "="*80)
    print("CUSTOM PIPELINE DEMO")
    print("="*80)
    
    X, y = make_classification(
        n_samples=500,
        n_features=12,
        n_informative=8,
        random_state=42
    )
    
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    train_df = df.iloc[:400]
    test_df = df.iloc[400:]
    
    sklearn_gen_transform = SklearnFeatureGenerator(
        enable_power_transform=True,
        enable_quantile_transform=False,
        verbosity=3
    )
    
    sklearn_gen_reduction = SklearnFeatureGenerator(
        enable_pca=True,
        pca_n_components=8,
        verbosity=3
    )
    
    custom_pipeline = PipelineFeatureGenerator(
        generators=[
            [sklearn_gen_transform],
            [sklearn_gen_reduction],
        ],
        verbosity=3
    )
    
    print("\n--- Training with multi-stage sklearn pipeline ---")
    predictor = TabularPredictor(
        label='target',
        verbosity=2
    ).fit(
        train_data=train_df,
        feature_generator=custom_pipeline,
        time_limit=60
    )
    
    print("\n--- Evaluating ---")
    performance = predictor.evaluate(test_df)
    print(f"Test performance: {performance}")


def demo_standalone_usage():
    """Demo using SklearnFeatureGenerator standalone (without TabularPredictor)"""
    print("\n" + "="*80)
    print("STANDALONE USAGE DEMO")
    print("="*80)
    
    X, y = make_classification(
        n_samples=200,
        n_features=10,
        n_informative=7,
        random_state=42
    )
    
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    X_train = pd.DataFrame(X[:150], columns=feature_names)
    X_test = pd.DataFrame(X[150:], columns=feature_names)
    y_train = pd.Series(y[:150], name='target')
    y_test = pd.Series(y[150:], name='target')
    
    print(f"Original training shape: {X_train.shape}")
    print(f"Original test shape: {X_test.shape}")
    
    generator = SklearnFeatureGenerator(
        enable_polynomial=True,
        polynomial_degree=2,
        polynomial_interaction_only=True,
        enable_pca=True,
        pca_n_components=15,
        verbosity=3
    )
    
    print("\n--- Fitting and transforming training data ---")
    X_train_transformed = generator.fit_transform(X_train, y_train)
    print(f"Transformed training shape: {X_train_transformed.shape}")
    print(f"Feature names (first 10): {X_train_transformed.columns[:10].tolist()}")
    
    print("\n--- Transforming test data ---")
    X_test_transformed = generator.transform(X_test)
    print(f"Transformed test shape: {X_test_transformed.shape}")
    
    print("\n--- Comparing feature counts ---")
    print(f"Original features: {X_train.shape[1]}")
    print(f"After polynomial: {45 if generator.enable_polynomial else X_train.shape[1]}")
    print(f"After PCA: {X_train_transformed.shape[1]}")


if __name__ == "__main__":
    print("SklearnFeatureGenerator Demo Suite")
    print("This demonstrates integration with AutoGluon's feature generation pipeline\n")
    
    demo_standalone_usage()
    
    demo_classification()
    
    demo_regression()
    
    demo_custom_pipeline()
    
    print("\n" + "="*80)
    print("All demos completed successfully!")
    print("="*80)
