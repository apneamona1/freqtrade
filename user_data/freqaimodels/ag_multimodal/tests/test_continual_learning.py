"""
Test continual learning functionality for AutoGluon Multimodal models.
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(SCRIPT_DIR)
FREQAIMODELS_DIR = os.path.dirname(APP_DIR)

sys.path.insert(0, FREQAIMODELS_DIR)

print("=" * 80)
print("AutoGluon Multimodal - Continual Learning Test")
print("=" * 80)


def test_continual_learning_config():
    """Test that continual learning configuration is correctly read."""
    print("\nTest: Continual Learning Configuration")
    print("-" * 40)
    
    try:
        from ag_multimodal.utils import MultimodalConfigMapper
        
        freqai_config_enabled = {
            "continual_learning": True,
            "autogluon_multimodal_parameters": {
                "time_limit": 600,
                "presets": "medium_quality"
            }
        }
        
        freqai_config_disabled = {
            "continual_learning": False,
            "autogluon_multimodal_parameters": {}
        }
        
        freqai_config_default = {
            "autogluon_multimodal_parameters": {}
        }
        
        mapper_enabled = MultimodalConfigMapper(freqai_config_enabled, problem_type="regression")
        mapper_disabled = MultimodalConfigMapper(freqai_config_disabled, problem_type="regression")
        mapper_default = MultimodalConfigMapper(freqai_config_default, problem_type="regression")
        
        assert mapper_enabled.is_continual_learning_enabled() == True, "Should be enabled"
        assert mapper_disabled.is_continual_learning_enabled() == False, "Should be disabled"
        assert mapper_default.is_continual_learning_enabled() == False, "Should default to False"
        
        print(f"  Enabled config: {mapper_enabled.is_continual_learning_enabled()}")
        print(f"  Disabled config: {mapper_disabled.is_continual_learning_enabled()}")
        print(f"  Default config: {mapper_default.is_continual_learning_enabled()}")
        print("✓ Continual learning configuration works correctly")
        return True
    except Exception as e:
        print(f"✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_persistence():
    """Test model persistence utilities."""
    print("\nTest: Model Persistence for Continual Learning")
    print("-" * 40)
    
    try:
        from ag_multimodal.utils import AutoGluonModelPersistence
        from pathlib import Path
        import tempfile
        
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "test_model"
            
            exists_before = AutoGluonModelPersistence.model_exists(model_path)
            assert exists_before == False, "Model should not exist yet"
            
            model_path.mkdir(parents=True)
            (model_path / "config.yaml").write_text("test: config")
            
            exists_after = AutoGluonModelPersistence.model_exists(model_path)
            assert exists_after == True, "Model should exist now"
            
            print(f"  Model exists before: {exists_before}")
            print(f"  Model exists after: {exists_after}")
            print("✓ Model persistence check works correctly")
            return True
    except Exception as e:
        print(f"✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    results = []
    
    results.append(test_continual_learning_config())
    results.append(test_model_persistence())
    
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)
    passed = sum(results)
    total = len(results)
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("\n✓ All continual learning tests passed!")
        sys.exit(0)
    else:
        print(f"\n✗ {total - passed} test(s) failed")
        sys.exit(1)
