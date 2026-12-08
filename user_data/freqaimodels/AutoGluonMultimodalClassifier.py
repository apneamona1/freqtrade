"""
FreqAI entrypoint for AutoGluonMultimodalClassifier.

This wrapper enables FreqAI to discover and use the model via --freqaimodel parameter.
The actual implementation is in the ag_multimodal package.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from ag_multimodal.models import AutoGluonMultimodalClassifier

__all__ = ["AutoGluonMultimodalClassifier"]
