"""
Configuration mapper for FreqAI config.json to AutoGluon parameters.

This module handles the translation between FreqAI's configuration format
and AutoGluon's expected parameters.
"""

from typing import Any, Dict, Optional, List
import logging

logger = logging.getLogger(__name__)


class AutoGluonConfigMapper:
    """
    Maps FreqAI configuration to AutoGluon TabularPredictor parameters.
    
    This class extracts AutoGluon-specific settings from FreqAI's config.json
    and provides them in the format expected by AutoGluon's API.
    
    Parameters
    ----------
    freqai_config : Dict[str, Any]
        The freqai section from config.json
    
    Examples
    --------
    >>> config = {
    ...     "freqai": {
    ...         "autogluon_parameters": {
    ...             "time_limit": 300,
    ...             "presets": "best_quality",
    ...             "eval_metric": "root_mean_squared_error"
    ...         }
    ...     }
    ... }
    >>> mapper = AutoGluonConfigMapper(config["freqai"])
    >>> predictor_params = mapper.get_predictor_init_params()
    >>> fit_params = mapper.get_fit_params()
    """
    
    DEFAULT_PRESETS = "medium_quality"
    DEFAULT_TIME_LIMIT = 600
    DEFAULT_REGRESSION_METRIC = "root_mean_squared_error"
    DEFAULT_CLASSIFICATION_METRIC = "accuracy"
    
    VALID_PRESETS = [
        "best_quality",
        "high_quality",
        "good_quality",
        "medium_quality",
        "optimize_for_deployment",
        "interpretable",
        "extreme"  # New in AutoGluon v1.4.0 - best for datasets <30K samples
    ]
    
    VALID_REGRESSION_METRICS = [
        "root_mean_squared_error",
        "mean_squared_error",
        "mean_absolute_error",
        "r2",
        "median_absolute_error",
        "mean_absolute_percentage_error"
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
        "precision_macro",
        "precision_micro",
        "precision_weighted",
        "recall",
        "recall_macro",
        "recall_micro",
        "recall_weighted",
        "log_loss",
        "pac_score"
    ]
    
    def __init__(self, freqai_config: Dict[str, Any], problem_type: str = "regression"):
        self.freqai_config = freqai_config
        self.autogluon_params = freqai_config.get("autogluon_parameters", {})
        self.problem_type = problem_type
    
    def get_predictor_init_params(self) -> Dict[str, Any]:
        """
        Get parameters for TabularPredictor initialization.
        
        Returns
        -------
        Dict[str, Any]
            Parameters for TabularPredictor.__init__()
        """
        params = {
            "problem_type": self.problem_type,
            "eval_metric": self.get_eval_metric(),
            "verbosity": self.get_verbosity()
        }
        
        if "sample_weight" in self.autogluon_params:
            params["sample_weight"] = self.autogluon_params["sample_weight"]
            params["weight_evaluation"] = self.autogluon_params.get(
                "weight_evaluation", False
            )
        
        return params
    
    def get_fit_params(self) -> Dict[str, Any]:
        """
        Get parameters for TabularPredictor.fit().
        
        Note: The 'extreme' preset uses dynamic hyperparameters internally and
        does not accept custom hyperparameters. When using 'extreme', hyperparameters
        will be automatically excluded from fit params.
        
        Returns
        -------
        Dict[str, Any]
            Parameters for fit() method
        """
        presets = self.get_presets()
        
        params = {
            "time_limit": self.get_time_limit(),
            "presets": presets
        }
        
        # The 'extreme' preset uses _experimental_dynamic_hyperparameters=True internally
        # and does NOT accept custom hyperparameters
        if presets != "extreme":
            hyperparameters = self.get_hyperparameters()
            if hyperparameters:
                params["hyperparameters"] = hyperparameters
        else:
            # Log if user specified hyperparameters that will be ignored
            if self.get_hyperparameters():
                logger.warning(
                    "The 'extreme' preset uses dynamic hyperparameters and does not "
                    "accept custom hyperparameters. Your 'hyperparameters' config will be ignored."
                )
        
        num_bag_folds = self.autogluon_params.get("num_bag_folds")
        if num_bag_folds is not None:
            params["num_bag_folds"] = num_bag_folds
        
        num_bag_sets = self.autogluon_params.get("num_bag_sets")
        if num_bag_sets is not None:
            params["num_bag_sets"] = num_bag_sets
        
        num_stack_levels = self.autogluon_params.get("num_stack_levels")
        if num_stack_levels is not None:
            params["num_stack_levels"] = num_stack_levels
        
        holdout_frac = self.autogluon_params.get("holdout_frac")
        if holdout_frac is not None:
            params["holdout_frac"] = holdout_frac
        
        excluded_model_types = self.autogluon_params.get("excluded_model_types")
        if excluded_model_types:
            params["excluded_model_types"] = excluded_model_types
        
        ag_args_fit = self.autogluon_params.get("ag_args_fit")
        if ag_args_fit:
            params["ag_args_fit"] = ag_args_fit
        
        return params
    
    def get_time_limit(self) -> int:
        """
        Get time limit for training in seconds.
        
        Returns
        -------
        int
            Time limit in seconds
        """
        time_limit = self.autogluon_params.get("time_limit", self.DEFAULT_TIME_LIMIT)
        
        if not isinstance(time_limit, (int, float)) or time_limit <= 0:
            logger.warning(
                f"Invalid time_limit {time_limit}, using default {self.DEFAULT_TIME_LIMIT}"
            )
            return self.DEFAULT_TIME_LIMIT
        
        return int(time_limit)
    
    def get_presets(self) -> str:
        """
        Get quality preset for AutoGluon.
        
        AutoGluon v1.4.0+ supports the 'extreme' preset which uses meta-learned
        models (TabPFNv2, TabICL, Mitra, TabM) optimized for datasets <30K samples.
        This preset significantly outperforms 'best_quality' on smaller datasets.
        
        Returns
        -------
        str
            Quality preset name
        """
        presets = self.autogluon_params.get("presets", self.DEFAULT_PRESETS)
        
        if presets not in self.VALID_PRESETS:
            logger.warning(
                f"Invalid presets '{presets}', using default '{self.DEFAULT_PRESETS}'. "
                f"Valid options: {self.VALID_PRESETS}"
            )
            return self.DEFAULT_PRESETS
        
        if presets == "extreme":
            logger.info(
                "Using 'extreme' preset (AutoGluon v1.4.0+). "
                "This preset is optimized for datasets <30K samples and uses "
                "meta-learned models (TabPFNv2, TabICL, Mitra, TabM). "
                "Requires autogluon.tabular[all] with PyTorch dependencies."
            )
        
        return presets
    
    def get_eval_metric(self) -> str:
        """
        Get evaluation metric for model selection.
        
        Returns
        -------
        str
            Evaluation metric name
        """
        default_metric = (self.DEFAULT_REGRESSION_METRIC if self.problem_type == "regression" 
                         else self.DEFAULT_CLASSIFICATION_METRIC)
        eval_metric = self.autogluon_params.get("eval_metric", default_metric)
        
        valid_metrics = (self.VALID_REGRESSION_METRICS if self.problem_type == "regression"
                        else self.VALID_CLASSIFICATION_METRICS)
        
        if eval_metric not in valid_metrics:
            logger.warning(
                f"Unknown eval_metric '{eval_metric}' for {self.problem_type}, "
                f"using default '{default_metric}'. Valid options: {valid_metrics[:5]}..."
            )
            return default_metric
        
        return eval_metric
    
    def get_hyperparameters(self) -> Optional[Dict[str, Any]]:
        """
        Get model-specific hyperparameters.
        
        Returns
        -------
        Dict[str, Any] or None
            Hyperparameters dict or None
        """
        return self.autogluon_params.get("hyperparameters")
    
    def get_verbosity(self) -> int:
        """
        Get verbosity level for AutoGluon logging.
        
        Returns
        -------
        int
            Verbosity level (0-4)
        """
        verbosity = self.autogluon_params.get("verbosity", 2)
        
        if not isinstance(verbosity, int) or verbosity < 0 or verbosity > 4:
            logger.warning(f"Invalid verbosity {verbosity}, using default 2")
            return 2
        
        return verbosity
    
    def get_feature_generator_config(self) -> Dict[str, Any]:
        """
        Get configuration for AutoGluon feature generators.
        
        Returns
        -------
        Dict[str, Any]
            Feature generator configuration
        """
        feature_config = self.autogluon_params.get("feature_engineering", {})
        
        return {
            "enable_numeric_features": feature_config.get("enable_numeric_features", True),
            "enable_categorical_features": feature_config.get("enable_categorical_features", True),
            "enable_datetime_features": feature_config.get("enable_datetime_features", True),
            "enable_text_special_features": feature_config.get("enable_text_special_features", False),
            "enable_text_ngram_features": feature_config.get("enable_text_ngram_features", False),
            "enable_raw_text_features": feature_config.get("enable_raw_text_features", False),
            "enable_vision_features": feature_config.get("enable_vision_features", False)
        }
    
    def get_sklearn_preprocessing_config(self) -> List[Dict[str, Any]]:
        """
        Get sklearn preprocessing transformers configuration.
        
        Returns
        -------
        List[Dict[str, Any]]
            List of sklearn transformer configurations
        """
        return self.autogluon_params.get("sklearn_preprocessing", [])
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Get all AutoGluon parameters as a dictionary.
        
        Returns
        -------
        Dict[str, Any]
            Complete AutoGluon configuration
        """
        return {
            "predictor_init": self.get_predictor_init_params(),
            "fit": self.get_fit_params(),
            "feature_generator": self.get_feature_generator_config(),
            "sklearn_preprocessing": self.get_sklearn_preprocessing_config()
        }
    
    def __repr__(self) -> str:
        """String representation."""
        return (
            f"AutoGluonConfigMapper("
            f"presets='{self.get_presets()}', "
            f"time_limit={self.get_time_limit()}, "
            f"eval_metric='{self.get_eval_metric()}')"
        )
