"""
FreqAI entrypoint for AutoGluonMultimodalRegressor.

This wrapper enables FreqAI to discover and use the model via --freqaimodel parameter.
The actual implementation is in the ag_multimodal package.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from ag_multimodal.models import AutoGluonMultimodalRegressor

__all__ = ["AutoGluonMultimodalRegressor"]
