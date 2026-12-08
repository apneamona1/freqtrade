"""
Model persistence utilities for AutoGluon MultiModalPredictor.

Handles saving and loading trained models.
"""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class AutoGluonModelPersistence:
    """
    Handles saving and loading of AutoGluon MultiModalPredictor models.
    
    Compatible with AutoGluon's native save/load functionality.
    """
    
    @staticmethod
    def save_model(predictor, path: Path) -> None:
        """
        Save AutoGluon model to disk.
        
        Args:
            predictor: Trained MultiModalPredictor instance
            path: Directory path to save model
        """
        try:
            path_str = str(path)
            predictor.save(path_str)
            logger.info(f"Model saved successfully to {path_str}")
        except Exception as e:
            logger.error(f"Error saving model to {path}: {e}")
            raise
    
    @staticmethod
    def load_model(path: Path):
        """
        Load AutoGluon model from disk.
        
        Args:
            path: Directory path containing saved model
            
        Returns:
            Loaded MultiModalPredictor instance
        """
        try:
            from autogluon.multimodal import MultiModalPredictor
            
            path_str = str(path)
            predictor = MultiModalPredictor.load(path_str)
            logger.info(f"Model loaded successfully from {path_str}")
            return predictor
        except Exception as e:
            logger.error(f"Error loading model from {path}: {e}")
            raise
    
    @staticmethod
    def model_exists(path: Path) -> bool:
        """
        Check if a saved model exists at the given path.
        
        Args:
            path: Directory path to check
            
        Returns:
            True if model exists, False otherwise
        """
        return path.exists() and (path / "config.yaml").exists()
