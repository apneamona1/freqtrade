"""
AutoGluon Multimodal App for FreqAI

A self-contained integration package that enables multimodal machine learning
for FreqAI trading strategies using AutoGluon's MultiModalPredictor.

This app supports:
- Tabular data (market indicators)
- Text data (news, sentiment)
- Image data (chart patterns)
- Continual learning for incremental updates

AWS SageMaker/cloud wrappers are excluded from the consolidated branch.
Usage in FreqAI config:
    "freqai": {
        "freqaimodel": "AutoGluonMultimodalRegressor"
    }
"""

__version__ = "1.0.0"
__app_name__ = "ag_multimodal"

from .models import (
    AutoGluonMultimodalRegressor,
    AutoGluonMultimodalClassifier,
)

__all__ = [
    "AutoGluonMultimodalRegressor",
    "AutoGluonMultimodalClassifier",
]
