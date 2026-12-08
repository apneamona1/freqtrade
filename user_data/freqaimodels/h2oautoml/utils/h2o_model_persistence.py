"""
H2O Model Persistence.

Handles saving and loading of H2O AutoML models with metadata.
"""

import json
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class H2OModelPersistence:
    """
    H2O-specific model save/load functionality.
    
    H2O models are saved as binary files rather than directories,
    and AutoML metadata must be saved separately since H2O doesn't
    persist the entire AutoML object.
    """
    
    @staticmethod
    def save_model(aml: Any, path: Path, leader_only: bool = True) -> None:
        """
        Save H2O AutoML leader model and metadata.
        
        Args:
            aml: H2OAutoML instance
            path: Directory path to save model
            leader_only: If True, save only the leader model (default)
        
        Raises:
            RuntimeError: If model save fails
        """
        import h2o
        
        try:
            path.mkdir(parents=True, exist_ok=True)
            
            if leader_only:
                leader_path = h2o.save_model(
                    model=aml.leader,
                    path=str(path),
                    force=True
                )
                
                leaderboard_df = aml.leaderboard.as_data_frame()
                
                metadata = {
                    "leader_model_id": aml.leader.model_id,
                    "leader_path": leader_path,
                    "leaderboard": leaderboard_df.to_dict('records'),
                    "model_type": str(type(aml.leader)),
                }
                
                metadata_path = path / "automl_metadata.json"
                with open(metadata_path, "w") as f:
                    json.dump(metadata, f, indent=2)
                
                logger.info(f"H2O model saved to {path}")
                logger.info(f"Leader model: {aml.leader.model_id}")
            
        except Exception as e:
            logger.error(f"Failed to save H2O model: {str(e)}")
            raise RuntimeError(f"Model save failed: {str(e)}")
    
    @staticmethod
    def load_model(path: Path) -> Any:
        """
        Load H2O model from disk.
        
        Args:
            path: Directory path containing saved model
        
        Returns:
            Loaded H2O model
        
        Raises:
            FileNotFoundError: If model files not found
            RuntimeError: If model load fails
        """
        import h2o
        
        try:
            metadata_path = path / "automl_metadata.json"
            
            if not metadata_path.exists():
                raise FileNotFoundError(f"Model metadata not found at {metadata_path}")
            
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            
            leader_path = metadata["leader_path"]
            
            model = h2o.load_model(leader_path)
            
            logger.info(f"H2O model loaded from {path}")
            logger.info(f"Model ID: {model.model_id}")
            
            return model
            
        except FileNotFoundError:
            raise
        except Exception as e:
            logger.error(f"Failed to load H2O model: {str(e)}")
            raise RuntimeError(f"Model load failed: {str(e)}")
    
    @staticmethod
    def get_model_metadata(path: Path) -> Optional[dict]:
        """
        Get model metadata without loading the full model.
        
        Args:
            path: Directory path containing saved model
        
        Returns:
            Metadata dictionary, or None if not found
        """
        try:
            metadata_path = path / "automl_metadata.json"
            
            if not metadata_path.exists():
                return None
            
            with open(metadata_path, "r") as f:
                return json.load(f)
                
        except Exception as e:
            logger.warning(f"Failed to read model metadata: {str(e)}")
            return None
