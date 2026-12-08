"""
Integration tests for AutoGluon Multimodal FreqAI models.

Tests multimodal data pipeline, configuration, and model initialization.
"""

import sys
import os
import tempfile
import pandas as pd
import numpy as np
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(SCRIPT_DIR)
FREQAIMODELS_DIR = os.path.dirname(APP_DIR)

sys.path.insert(0, FREQAIMODELS_DIR)

print("=" * 80)
print("AutoGluon Multimodal Integration Tests")
print("=" * 80)


def test_imports():
    """Test 1: Validate imports."""
    print("\nTest 1: Import validation")
    print("-" * 40)
    
    try:
        from ag_multimodal.utils import MultimodalConfigMapper, AutoGluonModelPersistence
        from ag_multimodal.pipeline import (
            MultiModalDataPipeline, TextPreprocessor, ImagePreprocessor, FusionStrategy
        )
        
        print("✓ All multimodal modules imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_config_mapper_regression():
    """Test 2: MultimodalConfigMapper for regression."""
    print("\nTest 2: MultimodalConfigMapper (regression)")
    print("-" * 40)
    
    try:
        from ag_multimodal.utils import MultimodalConfigMapper
        
        freqai_config = {
            "autogluon_multimodal_parameters": {
                "time_limit": 600,
                "presets": "medium_quality",
                "eval_metric": "root_mean_squared_error",
                "modality_columns": {
                    "text": ["news"],
                    "image": ["chart"],
                    "tabular": ["rsi", "macd"]
                }
            }
        }
        
        mapper = MultimodalConfigMapper(freqai_config, problem_type="regression")
        
        init_params = mapper.get_predictor_init_params()
        fit_params = mapper.get_fit_params()
        modality_config = mapper.get_modality_config()
        
        print(f"  Init params: {init_params}")
        print(f"  Fit params: {fit_params}")
        print(f"  Modality config: {modality_config}")
        print("✓ ConfigMapper (regression) works correctly")
        return True
    except Exception as e:
        print(f"✗ ConfigMapper test failed: {e}")
        return False


def test_config_mapper_classification():
    """Test 3: MultimodalConfigMapper for classification."""
    print("\nTest 3: MultimodalConfigMapper (classification)")
    print("-" * 40)
    
    try:
        from ag_multimodal.utils import MultimodalConfigMapper
        
        freqai_config = {
            "autogluon_multimodal_parameters": {
                "time_limit": 600,
                "presets": "medium_quality",
                "eval_metric": "accuracy",
                "modality_columns": {
                    "text": ["sentiment"],
                    "tabular": ["volume", "price_change"]
                }
            }
        }
        
        mapper = MultimodalConfigMapper(freqai_config, problem_type="binary")
        
        init_params = mapper.get_predictor_init_params()
        fit_params = mapper.get_fit_params()
        
        print(f"  Init params: {init_params}")
        print(f"  Fit params: {fit_params}")
        print("✓ ConfigMapper (classification) works correctly")
        return True
    except Exception as e:
        print(f"✗ ConfigMapper test failed: {e}")
        return False


def test_data_pipeline():
    """Test 4: MultiModalDataPipeline with synthetic data."""
    print("\nTest 4: MultiModalDataPipeline")
    print("-" * 40)
    
    try:
        from ag_multimodal.pipeline import MultiModalDataPipeline
        
        df = pd.DataFrame({
            "news": ["Market bullish", "Fed raises rates", "Tech stocks rally"],
            "chart_path": ["/tmp/img1.png", "/tmp/img2.png", "/tmp/img3.png"],
            "rsi": [45.2, 67.8, 52.1],
            "macd": [0.5, -0.2, 0.1],
            "target": [1.5, -0.5, 0.8]
        })
        
        pipeline = MultiModalDataPipeline(
            text_columns=["news"],
            image_columns=["chart_path"],
            tabular_columns=["rsi", "macd"],
            verbosity=1
        )
        
        X = df.drop("target", axis=1)
        y = df["target"]
        
        X_transformed, y_transformed, _, _ = pipeline.fit_transform(X, y)
        
        summary = pipeline.get_modality_summary(X_transformed)
        
        print(f"  Input shape: {X.shape}")
        print(f"  Output shape: {X_transformed.shape}")
        print(f"  Modality summary: {summary}")
        print("✓ MultiModalDataPipeline works correctly")
        return True
    except Exception as e:
        print(f"✗ DataPipeline test failed: {e}")
        return False


def test_model_classes():
    """Test 5: Model class initialization."""
    print("\nTest 5: Model class initialization")
    print("-" * 40)
    
    try:
        from ag_multimodal import AutoGluonMultimodalRegressor, AutoGluonMultimodalClassifier
        
        config = {
            "freqai": {
                "autogluon_multimodal_parameters": {
                    "time_limit": 300,
                    "presets": "medium_quality",
                    "modality_columns": {
                        "text": [],
                        "image": [],
                        "tabular": ["rsi", "macd"]
                    }
                }
            }
        }
        
        regressor = AutoGluonMultimodalRegressor(**config)
        classifier = AutoGluonMultimodalClassifier(**config)
        
        print("✓ Both Regressor and Classifier initialized successfully")
        return True
    except Exception as e:
        print(f"✗ Model class test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_text_preprocessor():
    """Test 6: TextPreprocessor."""
    print("\nTest 6: TextPreprocessor")
    print("-" * 40)
    
    try:
        from ag_multimodal.pipeline import TextPreprocessor
        
        df = pd.DataFrame({
            "text1": ["Hello world", None, "  Spaces  "],
            "text2": ["Test", "Another test", ""]
        })
        
        preprocessor = TextPreprocessor()
        df_processed = preprocessor.preprocess(df, ["text1", "text2"])
        
        print(f"  Original:\n{df}")
        print(f"  Processed:\n{df_processed}")
        print("✓ TextPreprocessor works correctly")
        return True
    except Exception as e:
        print(f"✗ TextPreprocessor test failed: {e}")
        return False


def test_fusion_strategy():
    """Test 7: FusionStrategy."""
    print("\nTest 7: FusionStrategy")
    print("-" * 40)
    
    try:
        from ag_multimodal.pipeline import FusionStrategy
        
        strategy1 = FusionStrategy(strategy="concat")
        config1 = strategy1.get_config()
        
        strategy2 = FusionStrategy(strategy="attention", fusion_params={"num_heads": 8})
        config2 = strategy2.get_config()
        
        recommended = FusionStrategy.get_recommended_strategy(
            has_text=True, has_image=True, has_tabular=True
        )
        
        print(f"  Concat config: {config1}")
        print(f"  Attention config: {config2}")
        print(f"  Recommended for all modalities: {recommended}")
        print("✓ FusionStrategy works correctly")
        return True
    except Exception as e:
        print(f"✗ FusionStrategy test failed: {e}")
        return False


def run_all_tests():
    """Run all tests and report results."""
    tests = [
        test_imports,
        test_config_mapper_regression,
        test_config_mapper_classification,
        test_data_pipeline,
        test_model_classes,
        test_text_preprocessor,
        test_fusion_strategy,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"✗ Test failed with exception: {e}")
            results.append(False)
    
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)
    passed = sum(results)
    total = len(results)
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("\n✓ All tests passed!")
        return 0
    else:
        print(f"\n✗ {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    exit_code = run_all_tests()
    sys.exit(exit_code)
