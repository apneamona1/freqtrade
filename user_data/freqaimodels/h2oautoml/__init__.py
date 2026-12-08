"""
H2O AutoML integration for FreqAI.

This module provides H2O AutoML model classes for FreqTrade's FreqAI framework.
Supports both regression and classification tasks with automated model selection,
hyperparameter tuning, and distributed computing capabilities.
"""

__version__ = "1.0.0"

from .pipeline import (
    H2ODataPipeline,
    H2OServerManager
)
from .utils import (
    H2OConfigMapper,
    H2OModelPersistence
)

__all__ = [
    "H2ODataPipeline",
    "H2OServerManager",
    "H2OConfigMapper",
    "H2OModelPersistence",
]
