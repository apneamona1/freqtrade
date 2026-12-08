"""
Fusion strategies for combining multiple modalities.

Defines how text, image, and tabular features are combined in multimodal models.
"""

import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)


class FusionStrategy:
    """
    Manages fusion strategies for multimodal learning.
    
    Strategies:
    - concat: Concatenate all modality embeddings
    - attention: Use attention mechanism to weight modalities
    - weighted: Weighted sum of modality embeddings
    """
    
    VALID_STRATEGIES = ["concat", "attention", "weighted"]
    DEFAULT_STRATEGY = "concat"
    
    def __init__(self, strategy: str = "concat", fusion_params: Dict[str, Any] = None):
        """
        Initialize fusion strategy.
        
        Args:
            strategy: Fusion strategy name
            fusion_params: Additional fusion parameters
        """
        self.strategy = strategy if strategy in self.VALID_STRATEGIES else self.DEFAULT_STRATEGY
        self.fusion_params = fusion_params or {}
        
        if self.strategy != strategy:
            logger.warning(
                f"Invalid fusion strategy '{strategy}'. Using '{self.DEFAULT_STRATEGY}'. "
                f"Valid options: {self.VALID_STRATEGIES}"
            )
    
    def get_config(self) -> Dict[str, Any]:
        """
        Get fusion configuration for AutoGluon.
        
        Returns:
            Dictionary with fusion parameters
        """
        config = {
            "fusion_strategy": self.strategy,
        }
        
        if self.strategy == "concat":
            config["fusion_hidden_size"] = self.fusion_params.get("hidden_size", 128)
        
        elif self.strategy == "attention":
            config["fusion_num_heads"] = self.fusion_params.get("num_heads", 4)
            config["fusion_hidden_size"] = self.fusion_params.get("hidden_size", 128)
        
        elif self.strategy == "weighted":
            config["fusion_weights"] = self.fusion_params.get(
                "weights",
                {"text": 0.33, "image": 0.33, "tabular": 0.34}
            )
        
        return config
    
    @staticmethod
    def get_recommended_strategy(
        has_text: bool,
        has_image: bool,
        has_tabular: bool
    ) -> str:
        """
        Get recommended fusion strategy based on available modalities.
        
        Args:
            has_text: Whether text data is available
            has_image: Whether image data is available
            has_tabular: Whether tabular data is available
            
        Returns:
            Recommended strategy name
        """
        modality_count = sum([has_text, has_image, has_tabular])
        
        if modality_count <= 1:
            return "concat"
        elif modality_count == 2:
            return "concat"
        else:
            return "attention"
