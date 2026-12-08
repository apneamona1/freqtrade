"""
AutoGluonMultilabelRegressor: FreqAI model for multi-label regression using AutoGluon.

This model enables predicting multiple target variables simultaneously using
AutoGluon's TabularPredictor for each target.
"""

import logging
import pandas as pd
import numpy as np
import sys
from pathlib import Path
from typing import Any, Dict, Tuple, Optional, List

from freqtrade.freqai.base_models.BaseRegressionModel import BaseRegressionModel

sys.path.insert(0, str(Path(__file__).parent))

from autogluontabular.pipeline import AutoGluonDataPipeline, create_hybrid_pipeline
from autogluontabular.utils import AutoGluonConfigMapper, MultilabelPredictor
from autogluon.features.generators import AutoMLPipelineFeatureGenerator

logger = logging.getLogger(__name__)


class AutoGluonMultilabelRegressor(BaseRegressionModel):
    """
    AutoGluon-based multi-label regression model for FreqAI.
    
    This model trains separate TabularPredictor instances for multiple target variables,
    enabling multi-target predictions such as:
    - Multiple time horizons (1h, 4h, 24h price changes)
    - Multiple assets (predict portfolio of correlated pairs)
    - Multiple indicators (price, volume, volatility)
    
    Features:
    - Automated model selection per target
    - Independent hyperparameter tuning per target
    - Shared feature engineering pipeline
    - Parallel predictions for all targets
    
    Configuration via config.json:
    {
        "freqai": {
            "label_period_candles": 24,
            "feature_parameters": {
                "include_timeframes": ["5m", "15m", "1h"],
                "label_period_candles": 24,
                "include_corr_pairlist": ["BTC/USDT", "ETH/USDT"]
            },
            "autogluon_parameters": {
                "time_limit": 600,
                "presets": "best_quality",
                "eval_metric": "root_mean_squared_error",
                "multilabel": {
                    "enabled": true,
                    "labels": ["&-s_close", "&-s_high", "&-s_low"],
                    "time_limit_per_label": 200
                }
            }
        }
    }
    
    Example Usage in Strategy:
    ```python
    def populate_any_indicators(self, pair, df, tf, informative=None, ...):
        # Define multiple targets
        df['&-s_close'] = df['close'].shift(-24) / df['close'] - 1
        df['&-s_high'] = df['high'].shift(-24) / df['close'] - 1
        df['&-s_low'] = df['low'].shift(-24) / df['close'] - 1
        return df
    ```
    """
    
    def __init__(self, **kwargs):
        """Initialize AutoGluonMultilabelRegressor."""
        super().__init__(**kwargs)
        
        self.data_pipeline: Optional[AutoGluonDataPipeline] = None
        self.predictor: Optional[MultilabelPredictor] = None
        self.label_columns: List[str] = []
        
        freqai_config = self.config.get("freqai", {})
        self.config_mapper = AutoGluonConfigMapper(freqai_config, problem_type='regression')
        
        self.multilabel_config = freqai_config.get("autogluon_parameters", {}).get("multilabel", {})
        
        if not self.multilabel_config.get("enabled", False):
            logger.warning(
                "Multilabel not enabled in config. "
                "Add 'multilabel': {'enabled': true} to autogluon_parameters"
            )
        
        logger.info(f"AutoGluonMultilabelRegressor initialized with config: {self.config_mapper}")
    
    def train(
        self,
        unfiltered_df: pd.DataFrame,
        pair: str,
        dk
    ) -> Any:
        """
        High-level training method following FreqAI's interface.
        
        Parameters
        ----------
        unfiltered_df : pd.DataFrame
            Raw dataframe with all features and labels
        pair : str
            Trading pair (e.g., 'BTC/USDT')
        dk : FreqaiDataKitchen
            FreqAI's data kitchen for data processing
        
        Returns
        -------
        MultilabelPredictor
            Trained multi-label predictor
        """
        self.dk = dk
        
        logger.info(f"Training AutoGluon multi-label model for {pair}")
        
        # Determine label columns
        self.label_columns = self._get_label_columns(dk)
        
        logger.info(f"Training {len(self.label_columns)} labels: {self.label_columns}")
        
        self._setup_data_pipeline()
        
        data_dictionary = dk.make_train_test_datasets(
            unfiltered_df[dk.training_features_list],
            unfiltered_df[self.label_columns]
        )
        
        if not self.freqai_info.get("fit_live_predictions_candles", 0) or not self.dd.historic_predictions:
            dk.fit_labels()
        
        dk.feature_pipeline = self.data_pipeline
        
        model = self.fit(data_dictionary, dk)
        
        return model
    
    def fit(self, data_dictionary: Dict, dk) -> MultilabelPredictor:
        """
        Core training logic using MultilabelPredictor.
        
        Parameters
        ----------
        data_dictionary : Dict
            Dictionary containing:
            - 'train_features': Training features DataFrame
            - 'train_labels': Training labels DataFrame (multiple columns)
            - 'test_features': Test features DataFrame (optional)
            - 'test_labels': Test labels DataFrame (optional)
        dk : FreqaiDataKitchen
            FreqAI's data kitchen
        
        Returns
        -------
        MultilabelPredictor
            Trained multi-label predictor
        """
        X_train = data_dictionary["train_features"]
        y_train = data_dictionary["train_labels"]
        
        # Ensure y_train is a DataFrame with multiple columns
        if len(y_train.shape) == 1 or y_train.shape[1] == 1:
            logger.error(
                f"Multi-label requires multiple target columns, got shape {y_train.shape}. "
                "Define multiple labels in your strategy using '&-s_' prefix."
            )
            raise ValueError("Must have multiple target columns for multi-label prediction")
        
        # Combine features and labels for AutoGluon
        train_data = X_train.copy()
        for label_col in y_train.columns:
            train_data[label_col] = y_train[label_col].values
        
        # Get model save path
        model_path = dk.data_path / "multilabel_model"
        model_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize MultilabelPredictor
        predictor_params = self.config_mapper.get_predictor_init_params()
        
        self.predictor = MultilabelPredictor(
            labels=list(y_train.columns),
            problem_types='regression',
            eval_metrics=predictor_params.get('eval_metric', 'root_mean_squared_error'),
            verbosity=predictor_params.get('verbosity', 2),
            path=str(model_path)
        )
        
        # Get fit parameters
        fit_params = self.config_mapper.get_fit_params()
        
        # Override time_limit for multi-label (per-label budget)
        if "time_limit_per_label" in self.multilabel_config:
            fit_params["time_limit"] = self.multilabel_config["time_limit_per_label"]
        elif "time_limit" in fit_params:
            # Distribute total time across labels
            fit_params["time_limit"] = fit_params["time_limit"] // len(y_train.columns)
        
        logger.info(f"Training with fit params: {fit_params}")
        logger.info(f"Training data shape: {train_data.shape}")
        logger.info(f"Labels: {list(y_train.columns)}")
        
        # Fit all predictors
        self.predictor.fit(train_data=train_data, **fit_params)
        
        # Log results for each label
        leaderboards = self.predictor.leaderboard(silent=True)
        for label, leaderboard in leaderboards.items():
            logger.info(f"\nLeaderboard for {label}:\n{leaderboard.head()}")
        
        return self.predictor
    
    def predict(
        self,
        unfiltered_df: pd.DataFrame,
        dk,
        first: bool = False
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Make predictions on new data for all labels.
        
        Parameters
        ----------
        unfiltered_df : pd.DataFrame
            Raw dataframe with features
        dk : FreqaiDataKitchen
            FreqAI's data kitchen
        first : bool
            Whether this is the first prediction
        
        Returns
        -------
        predictions : pd.DataFrame
            Model predictions for all labels
        do_predict : pd.DataFrame
            Dataframe indicating which predictions to use
        """
        filtered_df, _ = dk.filter_features(
            unfiltered_df,
            dk.training_features_list,
            training_filter=False
        )
        
        if self.predictor is None:
            raise RuntimeError("Model must be trained before making predictions")
        
        # Predict all labels at once
        predictions_df = self.predictor.predict(filtered_df, as_pandas=True)
        
        # Ensure column order matches dk.label_list
        if set(predictions_df.columns) != set(dk.label_list):
            logger.warning(
                f"Prediction columns {list(predictions_df.columns)} "
                f"don't match dk.label_list {dk.label_list}"
            )
        
        # Reorder columns to match dk.label_list
        predictions = predictions_df[dk.label_list]
        
        # Create do_predict DataFrame
        do_predict = pd.DataFrame(
            np.ones(len(filtered_df)),
            columns=["do_predict"],
            index=filtered_df.index
        )
        
        return predictions, do_predict
    
    def _get_label_columns(self, dk) -> List[str]:
        """
        Get list of label columns from config or dk.
        
        Parameters
        ----------
        dk : FreqaiDataKitchen
            FreqAI's data kitchen
        
        Returns
        -------
        List[str]
            List of label column names
        """
        # Try to get from config first
        if "labels" in self.multilabel_config:
            return self.multilabel_config["labels"]
        
        # Otherwise use all labels from dk
        if hasattr(dk, 'label_list') and len(dk.label_list) > 1:
            return dk.label_list
        
        # Fallback: look for columns with FreqAI label pattern
        logger.warning(
            "No labels specified in config and dk.label_list has only one column. "
            "Using dk.label_list"
        )
        return dk.label_list
    
    def _setup_data_pipeline(self):
        """Set up the data pipeline for feature engineering."""
        sklearn_preprocessing = self.config_mapper.get_sklearn_preprocessing_config()
        
        if sklearn_preprocessing:
            sklearn_transformers = self._create_sklearn_transformers(
                sklearn_preprocessing
            )
            
            self.data_pipeline = create_hybrid_pipeline(
                sklearn_transformers=sklearn_transformers,
                autogluon_config=self.config_mapper.get_feature_generator_config(),
                verbosity=self.config_mapper.get_verbosity()
            )
        else:
            feature_gen_config = self.config_mapper.get_feature_generator_config()
            feature_generator = AutoMLPipelineFeatureGenerator(**feature_gen_config)
            
            self.data_pipeline = AutoGluonDataPipeline(
                feature_generator=feature_generator,
                verbosity=self.config_mapper.get_verbosity()
            )
        
        logger.info(f"Data pipeline configured: {self.data_pipeline}")
    
    def _create_sklearn_transformers(self, sklearn_config: list):
        """
        Create sklearn transformers from configuration.
        
        Parameters
        ----------
        sklearn_config : list
            List of transformer configurations
        
        Returns
        -------
        list
            List of sklearn transformer instances
        """
        from sklearn.preprocessing import (
            StandardScaler, MinMaxScaler, RobustScaler,
            QuantileTransformer, PowerTransformer
        )
        from sklearn.decomposition import PCA
        
        transformer_map = {
            "StandardScaler": StandardScaler,
            "MinMaxScaler": MinMaxScaler,
            "RobustScaler": RobustScaler,
            "QuantileTransformer": QuantileTransformer,
            "PowerTransformer": PowerTransformer,
            "PCA": PCA
        }
        
        transformers = []
        
        for config in sklearn_config:
            transformer_name = config.get("transformer")
            params = config.get("params", {})
            
            if transformer_name in transformer_map:
                transformer_class = transformer_map[transformer_name]
                transformers.append(transformer_class(**params))
                logger.info(f"Added sklearn transformer: {transformer_name} with params {params}")
            else:
                logger.warning(
                    f"Unknown sklearn transformer: {transformer_name}. "
                    f"Available: {list(transformer_map.keys())}"
                )
        
        return transformers
