"""
AutoGluonClassifier: FreqAI model implementing AutoGluon's automated classification.

This model integrates AutoGluon's TabularPredictor into FreqAI's standardized
interface, providing automated model selection and training for classification tasks.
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
from freqtrade.freqai.base_models.BaseClassifierModel import BaseClassifierModel

# Add the freqaimodels directory to path so autogluontabular can be imported
sys.path.insert(0, str(Path(__file__).parent))

from autogluontabular.pipeline import AutoGluonDataPipeline, create_hybrid_pipeline
from autogluontabular.utils import AutoGluonConfigMapper

logger = logging.getLogger(__name__)


class AutoGluonClassifier(BaseClassifierModel):
    """
    AutoGluon-based classification model for FreqAI.
    
    This model implements FreqAI's standard interface while using AutoGluon's
    automated machine learning capabilities for classification tasks.
    
    Features:
    - Automated model selection from multiple algorithms
    - Hybrid feature engineering (AutoGluon + sklearn)
    - Ensemble learning with stacking and bagging
    - Automatic hyperparameter tuning
    - Quality presets for speed/accuracy trade-offs
    - Probability predictions for class confidence
    
    Configuration via config.json:
    {
        "freqai": {
            "autogluon_parameters": {
                "time_limit": 600,
                "presets": "best_quality",
                "eval_metric": "accuracy",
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
        """Initialize the AutoGluonClassifier."""
        super().__init__(**kwargs)
        
        self.data_pipeline: Optional[AutoGluonDataPipeline] = None
        self.predictor: Optional[TabularPredictor] = None
        self.label_column = "target"
        
        freqai_config = self.config.get("freqai", {})
        self.config_mapper = AutoGluonConfigMapper(freqai_config, problem_type="classification")
        
        logger.info(f"AutoGluonClassifier initialized with config: {self.config_mapper}")
    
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
        
        logger.info(f"Training AutoGluon classification model for {pair}")
        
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
        
        temp_dir = tempfile.mkdtemp(prefix="autogluon_classifier_")
        predictor_params["path"] = temp_dir
        
        logger.info(f"Creating TabularPredictor for classification with params: {predictor_params}")
        self.predictor = TabularPredictor(**predictor_params)
        
        fit_params = self.config_mapper.get_fit_params()
        
        logger.info(f"Training with fit params: {fit_params}")
        logger.info(f"Training data shape: {train_data.shape}")
        logger.info(f"Class distribution:\n{train_data[self.label_column].value_counts()}")
        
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
    ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        """
        Make predictions on new data with class probabilities.
        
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
            Model predictions (class labels)
        do_predict : pd.DataFrame
            Dataframe indicating which predictions to use
        pred_proba : np.ndarray
            Class probabilities for each prediction
        """
        filtered_df, _ = dk.filter_features(
            unfiltered_df,
            dk.training_features_list,
            training_filter=False
        )
        
        if self.predictor is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        dk.data_dictionary["prediction_features"] = filtered_df
        
        if self.data_pipeline:
            X_pred, _, _, _ = self.data_pipeline.transform(
                filtered_df,
                y=None,
                sample_weight=None,
                feature_list=dk.training_features_list
            )
        else:
            X_pred = filtered_df
        
        # Get class predictions
        predictions_array = self.predictor.predict(X_pred)
        
        # Get class probabilities
        pred_proba = self.predictor.predict_proba(X_pred)
        if isinstance(pred_proba, pd.DataFrame):
            pred_proba = pred_proba.values
        
        predictions = pd.DataFrame(
            predictions_array,
            columns=[dk.label_list[0]],
            index=filtered_df.index
        )
        
        do_predict = np.ones(len(predictions))
        
        logger.info(f"Predictions shape: {predictions.shape}")
        logger.info(f"Probabilities shape: {pred_proba.shape}")
        logger.info(f"Prediction distribution:\n{predictions.iloc[:, 0].value_counts()}")
        
        self.dd.historic_predictions = pd.concat(
            [self.dd.historic_predictions, predictions],
            axis=0,
            ignore_index=True
        )
        
        return (predictions, do_predict, pred_proba)
    
    def _setup_data_pipeline(self):
        """
        Set up the feature engineering pipeline.
        
        Creates either a pure AutoGluon pipeline or a hybrid pipeline
        combining AutoGluon and sklearn transformers based on configuration.
        """
        autogluon_params = self.config.get("freqai", {}).get("autogluon_parameters", {})
        sklearn_preprocessing = autogluon_params.get("sklearn_preprocessing")
        
        if sklearn_preprocessing:
            logger.info("Creating hybrid pipeline (AutoGluon + sklearn)")
            self.data_pipeline = create_hybrid_pipeline(
                autogluon_config=autogluon_params,
                sklearn_config=sklearn_preprocessing,
                verbosity=self.config_mapper.get_verbosity()
            )
        else:
            logger.info("Creating AutoGluon data pipeline")
            fe_config = autogluon_params.get("feature_engineering", {})
            self.data_pipeline = AutoGluonDataPipeline(
                enable_autogluon_features=fe_config.get("enable_autogluon_features", True),
                enable_numeric_features=fe_config.get("enable_numeric_features", True),
                enable_categorical_features=fe_config.get("enable_categorical_features", True),
                enable_datetime_features=fe_config.get("enable_datetime_features", True),
                enable_text_features=fe_config.get("enable_text_features", False),
                verbosity=self.config_mapper.get_verbosity()
            )
