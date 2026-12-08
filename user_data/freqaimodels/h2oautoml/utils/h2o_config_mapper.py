"""
H2O Configuration Mapper.

Maps FreqAI configuration to H2O AutoML parameters, handling validation
and default values for both regression and classification tasks.
"""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class H2OConfigMapper:
    """
    Maps FreqAI configuration to H2O AutoML parameters.
    
    Handles:
    - Problem type validation (regression vs classification)
    - Metric validation and mapping
    - H2O-specific parameter extraction
    - Default value management
    - Algorithm selection
    """
    
    VALID_REGRESSION_METRICS = ["RMSE", "MSE", "MAE", "RMSLE", "deviance"]
    VALID_CLASSIFICATION_METRICS = ["AUC", "logloss", "mean_per_class_error", "AUCPR"]
    
    DEFAULT_MAX_MODELS = 20
    DEFAULT_NFOLDS = 5
    DEFAULT_STOPPING_ROUNDS = 3
    DEFAULT_STOPPING_TOLERANCE = 0.001
    DEFAULT_EXPLOITATION_RATIO = 0.0
    DEFAULT_MAX_RUNTIME_SECS = 600
    
    AVAILABLE_ALGOS = [
        "GLM",
        "GBM",
        "DRF",
        "XGBoost",
        "DeepLearning",
        "StackedEnsemble"
    ]
    
    def __init__(self, freqai_config: Dict[str, Any], problem_type: str = "regression"):
        """
        Initialize config mapper.
        
        Args:
            freqai_config: FreqAI configuration dictionary
            problem_type: Either "regression" or "classification"
        
        Raises:
            ValueError: If problem_type is invalid
        """
        if problem_type not in ["regression", "classification"]:
            raise ValueError(f"Invalid problem_type: {problem_type}. Must be 'regression' or 'classification'")
        
        self.problem_type = problem_type
        self.freqai_config = freqai_config
        self.h2o_params = freqai_config.get("h2o_automl_parameters", {})
        
        logger.info(f"H2OConfigMapper initialized for {problem_type}")
    
    def get_automl_params(self) -> Dict[str, Any]:
        """
        Get H2OAutoML initialization parameters.
        
        Returns:
            Dictionary of parameters for H2OAutoML constructor
        """
        params = {
            "max_runtime_secs": self.get_time_limit(),
            "max_models": self.h2o_params.get("max_models", self.DEFAULT_MAX_MODELS),
            "nfolds": self.h2o_params.get("nfolds", self.DEFAULT_NFOLDS),
            "stopping_metric": self.get_stopping_metric(),
            "stopping_rounds": self.h2o_params.get("stopping_rounds", self.DEFAULT_STOPPING_ROUNDS),
            "stopping_tolerance": self.h2o_params.get("stopping_tolerance", self.DEFAULT_STOPPING_TOLERANCE),
            "seed": self.h2o_params.get("seed", 42),
            "sort_metric": self.get_eval_metric(),
            "exploitation_ratio": self.h2o_params.get("exploitation_ratio", self.DEFAULT_EXPLOITATION_RATIO),
        }
        
        if "include_algos" in self.h2o_params:
            include_algos = self.h2o_params["include_algos"]
            self._validate_algos(include_algos)
            params["include_algos"] = include_algos
        
        if "exclude_algos" in self.h2o_params:
            exclude_algos = self.h2o_params["exclude_algos"]
            self._validate_algos(exclude_algos)
            params["exclude_algos"] = exclude_algos
        
        return params
    
    def get_h2o_init_params(self) -> Dict[str, Any]:
        """
        Get H2O server initialization parameters.
        
        Returns:
            Dictionary of parameters for h2o.init()
        """
        h2o_init = self.h2o_params.get("h2o_init_params", {})
        
        return {
            "max_mem_size": h2o_init.get("max_mem_size", "4G"),
            "nthreads": h2o_init.get("nthreads", -1),
            "strict_version_check": h2o_init.get("strict_version_check", False),
        }
    
    def get_time_limit(self) -> int:
        """
        Get time limit for AutoML training in seconds.
        
        Returns:
            Time limit in seconds
        """
        return self.h2o_params.get("max_runtime_secs", self.DEFAULT_MAX_RUNTIME_SECS)
    
    def get_eval_metric(self) -> str:
        """
        Get evaluation metric for model selection.
        
        Returns:
            Metric name (e.g., "RMSE", "AUC")
        
        Raises:
            ValueError: If metric is invalid for problem type
        """
        metric = self.h2o_params.get("sort_metric")
        
        if metric is None:
            metric = "RMSE" if self.problem_type == "regression" else "AUC"
        
        self._validate_metric(metric)
        return metric
    
    def get_stopping_metric(self) -> str:
        """
        Get stopping metric for early stopping.
        
        Returns:
            Metric name for stopping criteria
        """
        metric = self.h2o_params.get("stopping_metric")
        
        if metric is None:
            metric = "RMSE" if self.problem_type == "regression" else "AUC"
        
        self._validate_metric(metric)
        return metric
    
    def get_verbosity(self) -> int:
        """
        Get verbosity level.
        
        Returns:
            Verbosity level (0-3)
        """
        verbosity_map = {
            "quiet": 0,
            "info": 2,
            "debug": 3,
        }
        
        verbosity = self.h2o_params.get("verbosity", "info")
        return verbosity_map.get(verbosity, 2)
    
    def _validate_metric(self, metric: str) -> None:
        """
        Validate metric for problem type.
        
        Args:
            metric: Metric name to validate
        
        Raises:
            ValueError: If metric is invalid for problem type
        """
        if self.problem_type == "regression":
            valid_metrics = self.VALID_REGRESSION_METRICS
        else:
            valid_metrics = self.VALID_CLASSIFICATION_METRICS
        
        if metric not in valid_metrics:
            raise ValueError(
                f"Invalid metric '{metric}' for {self.problem_type}. "
                f"Valid metrics: {valid_metrics}"
            )
    
    def _validate_algos(self, algos: List[str]) -> None:
        """
        Validate algorithm list.
        
        Args:
            algos: List of algorithm names
        
        Raises:
            ValueError: If any algorithm is invalid
        """
        invalid_algos = [algo for algo in algos if algo not in self.AVAILABLE_ALGOS]
        
        if invalid_algos:
            raise ValueError(
                f"Invalid algorithms: {invalid_algos}. "
                f"Available algorithms: {self.AVAILABLE_ALGOS}"
            )
