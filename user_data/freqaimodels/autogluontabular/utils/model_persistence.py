"""
Model persistence utilities for AutoGluon integration with FreqAI's file structure.

This module handles saving and loading AutoGluon models while maintaining
compatibility with FreqAI's expected file structure.
"""

import logging
import shutil
from pathlib import Path
from typing import Any, Optional
import json

from autogluon.tabular import TabularPredictor

logger = logging.getLogger(__name__)


class AutoGluonModelPersistence:
    """
    Handles saving and loading AutoGluon models within FreqAI's file structure.
    
    FreqAI expects models to be saved in:
    user_data/models/{identifier}/sub-train-{pair}_{timestamp}/
    
    AutoGluon saves complete model artifacts in its own directory structure.
    This class bridges the two systems.
    """
    
    @staticmethod
    def save_model(
        predictor: TabularPredictor,
        path: Path,
        model_filename: str = "autogluon_model"
    ) -> Path:
        """
        Save AutoGluon predictor to FreqAI's model directory.
        
        Parameters
        ----------
        predictor : TabularPredictor
            Trained AutoGluon predictor
        path : Path
            Directory where model should be saved (FreqAI's sub-train-* folder)
        model_filename : str
            Base name for the model directory
        
        Returns
        -------
        Path
            Path to saved model directory
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        model_dir = path / model_filename
        
        if model_dir.exists():
            shutil.rmtree(model_dir)
        
        predictor.save(str(model_dir))
        
        logger.info(f"AutoGluon model saved to {model_dir}")
        
        metadata = {
            "best_model": predictor.model_best,
            "eval_metric": predictor.eval_metric.name,
            "problem_type": predictor.problem_type,
            "label": predictor.label
        }
        
        metadata_path = path / f"{model_filename}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Model metadata saved to {metadata_path}")
        
        return model_dir
    
    @staticmethod
    def load_model(
        path: Path,
        model_filename: str = "autogluon_model"
    ) -> TabularPredictor:
        """
        Load AutoGluon predictor from FreqAI's model directory.
        
        Parameters
        ----------
        path : Path
            Directory where model is saved (FreqAI's sub-train-* folder)
        model_filename : str
            Base name of the model directory
        
        Returns
        -------
        TabularPredictor
            Loaded AutoGluon predictor
        """
        path = Path(path)
        model_dir = path / model_filename
        
        if not model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")
        
        predictor = TabularPredictor.load(str(model_dir))
        
        logger.info(f"AutoGluon model loaded from {model_dir}")
        
        metadata_path = path / f"{model_filename}_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            logger.info(f"Model metadata: {metadata}")
        
        return predictor
    
    @staticmethod
    def get_model_info(predictor: TabularPredictor) -> dict:
        """
        Extract information about the trained model.
        
        Parameters
        ----------
        predictor : TabularPredictor
            Trained AutoGluon predictor
        
        Returns
        -------
        dict
            Model information dictionary
        """
        info = {
            "best_model": predictor.model_best,
            "eval_metric": predictor.eval_metric.name,
            "problem_type": predictor.problem_type,
            "num_models": len(predictor.model_names()),
            "model_names": predictor.model_names()
        }
        
        try:
            leaderboard = predictor.leaderboard(silent=True)
            info["leaderboard_top5"] = leaderboard.head().to_dict()
        except Exception as e:
            logger.warning(f"Could not generate leaderboard: {e}")
        
        return info
