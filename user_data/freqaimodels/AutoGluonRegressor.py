"""
AutoGluonRegressor: FreqAI model implementing AutoGluon's automated regression.

This model integrates AutoGluon's TabularPredictor into FreqAI's standardized
interface, providing automated model selection and training for regression tasks.
"""

import logging
import pandas as pd
import numpy as np
import sys
from pathlib import Path
from typing import Any, Dict, Tuple, Optional
import shutil
import tempfile

from autogluon.tabular import TabularPredictor
from autogluon.features.generators import AutoMLPipelineFeatureGenerator

# FreqAI imports
from freqtrade.freqai.base_models.BaseRegressionModel import BaseRegressionModel

# Add the freqaimodels directory to path so autogluontabular can be imported
sys.path.insert(0, str(Path(__file__).parent))

from autogluontabular.pipeline import AutoGluonDataPipeline, create_hybrid_pipeline
from autogluontabular.utils import AutoGluonConfigMapper

logger = logging.getLogger(__name__)


class AutoGluonRegressor(BaseRegressionModel):
    """
    AutoGluon-based regression model for FreqAI.
    
    This model implements FreqAI's standard interface while using AutoGluon's
    automated machine learning capabilities for regression tasks.
    
    Features:
    - Automated model selection from multiple algorithms
    - Hybrid feature engineering (AutoGluon + sklearn)
    - Ensemble learning with stacking and bagging
    - Automatic hyperparameter tuning
    - Quality presets for speed/accuracy trade-offs
    
    Configuration via config.json:
    {
        "freqai": {
            "autogluon_parameters": {
                "time_limit": 600,
                "presets": "best_quality",
                "eval_metric": "root_mean_squared_error",
                "num_bag_folds": 5,
                "num_stack_levels": 1,
                "hyperparameters": {
                    "GBM": {},
                    "CAT": {},
                    "XGB": {},
                    "RF": {},
                    "NN_TORCH": {}
                },
                "feature_engineering": {
                    "enable_numeric_features": true,
                    "enable_categorical_features": true,
                    "enable_datetime_features": true
                },
                "sklearn_preprocessing": [
                    {"transformer": "StandardScaler"},
                    {"transformer": "QuantileTransformer", "params": {"output_distribution": "normal"}}
                ]
            }
        }
    }
    """
    
    def __init__(self, **kwargs):
        """Initialize the AutoGluonRegressor."""
        super().__init__(**kwargs)
        
        self.data_pipeline: Optional[AutoGluonDataPipeline] = None
        self.predictor: Optional[TabularPredictor] = None
        self.label_column = "target"
        
        freqai_config = self.config.get("freqai", {})
        self.config_mapper = AutoGluonConfigMapper(freqai_config)
        
        logger.info(f"AutoGluonRegressor initialized with config: {self.config_mapper}")
    
    def train(
        self,
        unfiltered_df: pd.DataFrame,
        pair: str,
        dk
    ) -> Any:
        """
        High-level training method following FreqAI's interface.
        
        This method:
        1. Sets up the data pipeline
        2. Prepares training and validation datasets
        3. Calls fit() to train the model
        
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
        TabularPredictor
            Trained AutoGluon predictor
        """
        self.dk = dk
        
        logger.info(f"Training AutoGluon model for {pair}")
        
        self._setup_data_pipeline()
        
        data_dictionary = dk.make_train_test_datasets(
            unfiltered_df[dk.training_features_list],
            unfiltered_df[dk.label_list]
        )
        
        if not self.freqai_info.get("fit_live_predictions_candles", 0) or not self.dd.historic_predictions:
            dk.fit_labels()
        
        dk.feature_pipeline = self.data_pipeline
        
        model = self.fit(data_dictionary, dk)
        
        return model
    
    def fit(self, data_dictionary: Dict, dk) -> TabularPredictor:
        """
        Core training logic using AutoGluon's TabularPredictor.
        
        Parameters
        ----------
        data_dictionary : Dict
            Dictionary containing:
            - 'train_features': Training features DataFrame
            - 'train_labels': Training labels DataFrame
            - 'test_features': Test features DataFrame (optional)
            - 'test_labels': Test labels DataFrame (optional)
        dk : FreqaiDataKitchen
            FreqAI's data kitchen
        
        Returns
        -------
        TabularPredictor
            Trained AutoGluon predictor
        """
        X_train = data_dictionary["train_features"]
        y_train = data_dictionary["train_labels"]
        
        if len(y_train.shape) > 1 and y_train.shape[1] > 1:
            logger.warning(
                f"AutoGluon expects single target, got {y_train.shape[1]} targets. "
                "Using first column."
            )
            y_train = y_train.iloc[:, 0]
        
        train_data = X_train.copy()
        train_data[self.label_column] = y_train.values
        
        predictor_params = self.config_mapper.get_predictor_init_params()
        predictor_params["label"] = self.label_column
        
        temp_dir = tempfile.mkdtemp(prefix="autogluon_")
        predictor_params["path"] = temp_dir
        
        logger.info(f"Creating TabularPredictor with params: {predictor_params}")
        self.predictor = TabularPredictor(**predictor_params)
        
        fit_params = self.config_mapper.get_fit_params()
        
        logger.info(f"Training with fit params: {fit_params}")
        logger.info(f"Training data shape: {train_data.shape}")
        
        self.predictor.fit(train_data=train_data, **fit_params)
        
        leaderboard = self.predictor.leaderboard(silent=True)
        logger.info(f"Model training complete. Leaderboard:\n{leaderboard.head()}")
        
        best_model = self.predictor.model_best
        logger.info(f"Best model: {best_model}")
        
        return self.predictor
    
    def predict(
        self,
        unfiltered_df: pd.DataFrame,
        dk,
        first: bool = False
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Make predictions on new data.
        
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
            Model predictions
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
        
        predictions_array = self.predictor.predict(filtered_df)
        
        if isinstance(predictions_array, pd.Series):
            predictions_array = predictions_array.values
        
        if len(predictions_array.shape) == 1:
            predictions_array = predictions_array.reshape(-1, 1)
        
        predictions = pd.DataFrame(
            predictions_array,
            columns=dk.label_list,
            index=filtered_df.index
        )
        
        if dk.DI_values.any():
            do_predict = pd.DataFrame(
                np.ones(len(filtered_df)),
                columns=["do_predict"],
                index=filtered_df.index
            )
        else:
            do_predict = pd.DataFrame(
                np.ones(len(filtered_df)),
                columns=["do_predict"],
                index=filtered_df.index
            )
        
        return predictions, do_predict
    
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
