"""
Configuration mapper for AutoGluon MultiModalPredictor parameters.

Maps FreqAI configuration to MultiModalPredictor initialization and fit parameters.
"""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class MultimodalConfigMapper:
    """
    Maps FreqAI configuration to AutoGluon MultiModalPredictor parameters.
    
    Handles:
    - Problem type (regression/classification)
    - Quality presets
    - Evaluation metrics
    - Modality-specific settings (text, image, tabular)
    - Hyperparameters for transformers and fusion
    """
    
    DEFAULT_TEXT_MODEL = "hf_text"
    DEFAULT_IMAGE_MODEL = "timm_image"
    DEFAULT_FUSION_STRATEGY = "concat"
    
    DEFAULT_PRESETS = "medium_quality"
    DEFAULT_TIME_LIMIT = 1200
    DEFAULT_REGRESSION_METRIC = "root_mean_squared_error"
    DEFAULT_CLASSIFICATION_METRIC = "accuracy"
    
    VALID_PRESETS = [
        "best_quality",
        "high_quality",
        "good_quality",
        "medium_quality",
        "optimize_for_deployment",
        "interpretable",
    ]
    
    VALID_REGRESSION_METRICS = [
        "root_mean_squared_error",
        "mean_squared_error",
        "mean_absolute_error",
        "r2",
        "pearsonr",
        "spearmanr",
    ]
    
    VALID_CLASSIFICATION_METRICS = [
        "accuracy",
        "balanced_accuracy",
        "f1",
        "f1_macro",
        "f1_micro",
        "f1_weighted",
        "roc_auc",
        "roc_auc_ovo_macro",
        "average_precision",
        "precision",
        "recall",
    ]
    
    def __init__(self, freqai_config: Dict[str, Any], problem_type: str = "regression"):
        """
        Initialize configuration mapper.
        
        Args:
            freqai_config: FreqAI configuration dictionary
            problem_type: "regression" or "classification"
        """
        self.freqai_config = freqai_config
        self.multimodal_params = freqai_config.get("autogluon_multimodal_parameters", {})
        self.problem_type = problem_type
        
        self._validate_config()
    
    def _validate_config(self) -> None:
        """Validate configuration parameters."""
        presets = self.get_presets()
        if presets and presets not in self.VALID_PRESETS:
            logger.warning(
                f"Invalid preset '{presets}'. Using default '{self.DEFAULT_PRESETS}'. "
                f"Valid options: {self.VALID_PRESETS}"
            )
        
        eval_metric = self.multimodal_params.get("eval_metric")
        if eval_metric:
            valid_metrics = (
                self.VALID_REGRESSION_METRICS
                if self.problem_type == "regression"
                else self.VALID_CLASSIFICATION_METRICS
            )
            if eval_metric not in valid_metrics:
                logger.warning(
                    f"Invalid metric '{eval_metric}' for {self.problem_type}. "
                    f"Valid options: {valid_metrics}"
                )
    
    def get_predictor_init_params(self) -> Dict[str, Any]:
        """
        Get parameters for MultiModalPredictor initialization.
        
        Returns:
            Dictionary of init parameters
        """
        params = {
            "problem_type": self.problem_type,
            "eval_metric": self.get_eval_metric(),
            "label": "target",
            "verbosity": self.multimodal_params.get("verbosity", 2),
        }
        
        path = self.multimodal_params.get("path")
        if path:
            params["path"] = path
        
        return params
    
    def get_fit_params(self) -> Dict[str, Any]:
        """
        Get parameters for MultiModalPredictor.fit().
        
        Returns:
            Dictionary of fit parameters
        """
        params = {}
        
        time_limit = self.get_time_limit()
        if time_limit:
            params["time_limit"] = time_limit
        
        presets = self.get_presets()
        if presets:
            params["presets"] = presets
        
        hyperparameters = self.get_hyperparameters()
        if hyperparameters:
            params["hyperparameters"] = hyperparameters
        
        num_gpus = self.multimodal_params.get("num_gpus")
        if num_gpus is not None:
            params["num_gpus"] = num_gpus
        
        return params
    
    def get_eval_metric(self) -> str:
        """Get evaluation metric for the problem type."""
        metric = self.multimodal_params.get("eval_metric")
        
        if not metric:
            return (
                self.DEFAULT_REGRESSION_METRIC
                if self.problem_type == "regression"
                else self.DEFAULT_CLASSIFICATION_METRIC
            )
        
        return metric
    
    def get_time_limit(self) -> Optional[int]:
        """Get training time limit in seconds."""
        return self.multimodal_params.get("time_limit", self.DEFAULT_TIME_LIMIT)
    
    def get_presets(self) -> Optional[str]:
        """Get quality preset."""
        return self.multimodal_params.get("presets", self.DEFAULT_PRESETS)
    
    def get_hyperparameters(self) -> Optional[Dict[str, Any]]:
        """
        Get model hyperparameters.
        
        Returns:
            Hyperparameters dictionary or None
        """
        hyperparams = self.multimodal_params.get("hyperparameters", {})
        
        if not hyperparams:
            hyperparams = self._get_default_hyperparameters()
        
        return hyperparams if hyperparams else None
    
    def _get_default_hyperparameters(self) -> Dict[str, Any]:
        """Get default hyperparameters for multimodal learning."""
        return {
            "model.hf_text.checkpoint_name": self.multimodal_params.get(
                "text_model_checkpoint", "google/electra-small-discriminator"
            ),
            "model.timm_image.checkpoint_name": self.multimodal_params.get(
                "image_model_checkpoint", "swin_tiny_patch4_window7_224"
            ),
            "model.fusion.hidden_size": self.multimodal_params.get("fusion_hidden_size", 128),
            "optimization.learning_rate": self.multimodal_params.get("learning_rate", 1e-4),
            "optimization.max_epochs": self.multimodal_params.get("max_epochs", 10),
        }
    
    def get_modality_config(self) -> Dict[str, List[str]]:
        """
        Get modality column configuration.
        
        Returns:
            Dictionary mapping modality types to column names
        """
        return self.multimodal_params.get(
            "modality_columns",
            {"text": [], "image": [], "tabular": []}
        )
    
    def is_continual_learning_enabled(self) -> bool:
        """
        Check if continual learning is enabled.
        
        Returns:
            True if continual_learning is enabled in FreqAI config
        """
        return self.freqai_config.get("continual_learning", False)
