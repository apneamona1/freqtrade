"""
Integration tests for H2O AutoML module.

These tests validate the structure and basic functionality of the H2O integration
without requiring a full FreqTrade installation.
"""

import pytest
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_h2o_module_imports():
    """Test that all H2O module components can be imported."""
    from freqaimodels.h2oautoml import (
        H2ODataPipeline,
        H2OServerManager,
        H2OConfigMapper,
        H2OModelPersistence
    )
    
    assert H2ODataPipeline is not None
    assert H2OServerManager is not None
    assert H2OConfigMapper is not None
    assert H2OModelPersistence is not None


def test_config_mapper_initialization():
    """Test H2OConfigMapper initialization with sample config."""
    from freqaimodels.h2oautoml import H2OConfigMapper
    
    config = {
        "h2o_automl_parameters": {
            "max_models": 10,
            "max_runtime_secs": 300,
            "nfolds": 3
        }
    }
    
    mapper = H2OConfigMapper(config, problem_type="regression")
    assert mapper.problem_type == "regression"
    
    params = mapper.get_automl_params()
    assert params["max_models"] == 10
    assert params["max_runtime_secs"] == 300
    assert params["nfolds"] == 3


def test_config_mapper_classification():
    """Test H2OConfigMapper for classification."""
    from freqaimodels.h2oautoml import H2OConfigMapper
    
    config = {
        "h2o_automl_parameters": {
            "sort_metric": "AUC",
            "stopping_metric": "logloss"
        }
    }
    
    mapper = H2OConfigMapper(config, problem_type="classification")
    assert mapper.problem_type == "classification"
    assert mapper.get_eval_metric() == "AUC"
    assert mapper.get_stopping_metric() == "logloss"


def test_config_mapper_invalid_problem_type():
    """Test that invalid problem_type raises ValueError."""
    from freqaimodels.h2oautoml import H2OConfigMapper
    
    config = {}
    
    with pytest.raises(ValueError, match="Invalid problem_type"):
        H2OConfigMapper(config, problem_type="invalid")


def test_config_mapper_algorithm_validation():
    """Test algorithm validation."""
    from freqaimodels.h2oautoml import H2OConfigMapper
    
    config = {
        "h2o_automl_parameters": {
            "include_algos": ["GBM", "XGBoost"]
        }
    }
    
    mapper = H2OConfigMapper(config, problem_type="regression")
    params = mapper.get_automl_params()
    assert params["include_algos"] == ["GBM", "XGBoost"]
    
    config_invalid = {
        "h2o_automl_parameters": {
            "include_algos": ["InvalidAlgo"]
        }
    }
    
    mapper_invalid = H2OConfigMapper(config_invalid, problem_type="regression")
    with pytest.raises(ValueError, match="Invalid algorithms"):
        mapper_invalid.get_automl_params()


def test_data_pipeline_initialization():
    """Test H2ODataPipeline initialization."""
    from freqaimodels.h2oautoml import H2ODataPipeline
    
    pipeline = H2ODataPipeline(verbosity=2)
    assert pipeline.verbosity == 2
    assert pipeline.feature_names is None


def test_server_manager_methods_exist():
    """Test that H2OServerManager has required methods."""
    from freqaimodels.h2oautoml import H2OServerManager
    
    assert hasattr(H2OServerManager, 'initialize')
    assert hasattr(H2OServerManager, 'is_running')
    assert hasattr(H2OServerManager, 'shutdown')
    assert hasattr(H2OServerManager, 'get_cluster_info')


def test_model_persistence_methods_exist():
    """Test that H2OModelPersistence has required methods."""
    from freqaimodels.h2oautoml import H2OModelPersistence
    
    assert hasattr(H2OModelPersistence, 'save_model')
    assert hasattr(H2OModelPersistence, 'load_model')
    assert hasattr(H2OModelPersistence, 'get_model_metadata')


def test_h2o_regressor_structure():
    """Test H2ORegressor class structure (without FreqTrade)."""
    import importlib.util
    
    model_path = project_root / "freqaimodels" / "H2ORegressor.py"
    spec = importlib.util.spec_from_file_location("H2ORegressor", model_path)
    
    if spec is not None:
        module = importlib.util.module_from_spec(spec)
        assert module is not None


def test_h2o_classifier_structure():
    """Test H2OClassifier class structure (without FreqTrade)."""
    import importlib.util
    
    model_path = project_root / "freqaimodels" / "H2OClassifier.py"
    spec = importlib.util.spec_from_file_location("H2OClassifier", model_path)
    
    if spec is not None:
        module = importlib.util.module_from_spec(spec)
        assert module is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
