"""
Feature engineering pipeline components for FreqAI-AutoGluon integration.

This module provides:
- Core pipeline orchestration (AutoGluonDataPipeline)
- Sklearn adapters for simple transformer wrapping
- Advanced feature generators for specialized transformations
"""

from autogluontabular.pipeline.sklearn_feature_adapter import (
    SKLearnFeatureAdapter,
    SKLearnPipelineAdapter
)
from autogluontabular.pipeline.autogluon_data_pipeline import (
    AutoGluonDataPipeline,
    create_hybrid_pipeline
)
from autogluontabular.pipeline.sklearn_feature_generator import SklearnFeatureGenerator
from autogluontabular.pipeline.dbscan_feature_generator import DBSCANFeatureGenerator
from autogluontabular.pipeline.dissimilarity_index_generator import DissimilarityIndexFeatureGenerator
from autogluontabular.pipeline.ensemble_outlier_generator import EnsembleOutlierGenerator
from autogluontabular.pipeline.svm_feature_generator import SVMFeatureGenerator

__all__ = [
    # Core pipeline
    'AutoGluonDataPipeline',
    'create_hybrid_pipeline',
    
    # Sklearn adapters (simple wrappers)
    'SKLearnFeatureAdapter',
    'SKLearnPipelineAdapter',
    
    # Advanced feature generators
    'SklearnFeatureGenerator',        # Comprehensive sklearn transformations
    'DBSCANFeatureGenerator',          # DBSCAN clustering features
    'DissimilarityIndexFeatureGenerator',  # Dissimilarity index features
    'EnsembleOutlierGenerator',        # Ensemble outlier detection
    'SVMFeatureGenerator'              # SVM-based features
]
