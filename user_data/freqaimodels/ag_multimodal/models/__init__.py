"""
Local AutoGluon Multimodal Models for FreqAI.

These models train on local GPU/CPU resources.
"""

from .AutoGluonMultimodalRegressor import AutoGluonMultimodalRegressor
from .AutoGluonMultimodalClassifier import AutoGluonMultimodalClassifier

__all__ = [
    "AutoGluonMultimodalRegressor",
    "AutoGluonMultimodalClassifier",
]
