"""
AutoGluon Feature Generators for Freqtrade/FreqAI

This package provides five production-ready AutoGluon feature generators
for advanced feature engineering, transformation, and outlier detection.

Generators:
    - SklearnFeatureGenerator: Scikit-learn based transformations
    - DissimilarityIndexFeatureGenerator: Distance-based outlier detection
    - DBSCANFeatureGenerator: Density-based outlier detection
    - SVMFeatureGenerator: One-Class SVM outlier detection
    - EnsembleOutlierGenerator: Ensemble voting for robust outlier detection

Installation in Freqtrade:
    Place this folder in user_data/ft_autogluon_generators/

Usage:
    from ft_autogluon_generators import EnsembleOutlierGenerator
    from ft_autogluon_generators import SklearnFeatureGenerator

Author: Freqtrade User
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "Freqtrade User"

from .generators import (
    SklearnFeatureGenerator,
    DissimilarityIndexFeatureGenerator,
    DBSCANFeatureGenerator,
    SVMFeatureGenerator,
    EnsembleOutlierGenerator,
)

__all__ = [
    "SklearnFeatureGenerator",
    "DissimilarityIndexFeatureGenerator",
    "DBSCANFeatureGenerator",
    "SVMFeatureGenerator",
    "EnsembleOutlierGenerator",
]
