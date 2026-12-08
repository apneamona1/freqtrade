"""
H2OClassifier: FreqAI model for H2O AutoML classification.

Integrates H2O's AutoML with FreqTrade's FreqAI framework for cryptocurrency
trading predictions using classification.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# FreqAI loads custom models from this directory as top-level modules.
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


try:
    import h2o
    from h2o.automl import H2OAutoML
    H2O_AVAILABLE = True
except ImportError:
    H2O_AVAILABLE = False
    logger.warning("H2O not installed. Install with: pip install h2o")


try:
    from freqtrade.freqai.base_models.BaseClassifierModel import BaseClassifierModel
    FREQAI_AVAILABLE = True
except ImportError:
    FREQAI_AVAILABLE = False
    BaseClassifierModel = object
    logger.warning("FreqTrade not installed. This is a FreqAI model - install FreqTrade to use.")


from h2oautoml.pipeline import H2ODataPipeline, H2OServerManager
from h2oautoml.utils import H2OConfigMapper, H2OModelPersistence


class H2OClassifier(BaseClassifierModel):
    """
    H2O AutoML classification model for FreqAI.
    
    Features:
    - Automated model selection (GBM, XGBoost, GLM, etc.)
    - Distributed computing support
    - Production-optimized algorithms
    - Automatic hyperparameter tuning
    
    Requirements:
    - Java Runtime Environment (JRE) 8+
    - Sufficient memory (configure max_mem_size in config)
    """
    
    def __init__(self, **kwargs):
        """Initialize H2OClassifier."""
        super().__init__(**kwargs)
        
        if not H2O_AVAILABLE:
            raise ImportError("H2O is required. Install with: pip install h2o")
        
        self.aml: Optional[H2OAutoML] = None
        self.leader_model = None
        self.label_column = "target"
        
        freqai_config = self.config.get("freqai", {})
        self.config_mapper = H2OConfigMapper(
            freqai_config,
            problem_type="classification"
        )
        
        self.data_pipeline = H2ODataPipeline(
            verbosity=self.config_mapper.get_verbosity()
        )
        
        logger.info("H2OClassifier initialized")
    
    def train(self, unfiltered_df: pd.DataFrame, pair: str, dk) -> Any:
        """
        Train H2O AutoML model.
        
        Args:
            unfiltered_df: Full dataset
            pair: Trading pair
            dk: FreqAI data kitchen
        
        Returns:
            Trained model
        """
        logger.info(f"Training H2O classification model for {pair}")
        
        data_dictionary = dk.make_train_test_datasets(
            features_filtered=unfiltered_df,
            labels_filtered=None
        )
        
        model = self.fit(data_dictionary, dk)
        
        return model
    
    def fit(self, data_dictionary: Dict, dk) -> Any:
        """
        Fit H2O AutoML on training data.
        
        Args:
            data_dictionary: Dictionary containing train/test data
            dk: FreqAI data kitchen
        
        Returns:
            Trained AutoML instance
        """
        h2o_params = self.config_mapper.get_h2o_init_params()
        H2OServerManager.initialize(**h2o_params)
        
        X_train = data_dictionary["train_features"]
        y_train = data_dictionary["train_labels"]
        sample_weight = data_dictionary.get("train_weights")
        
        X_train_h2o, y_train_h2o, _, feature_names = self.data_pipeline.fit_transform(
            X_train, y_train, sample_weight
        )
        
        if y_train_h2o is not None:
            train_frame = X_train_h2o.cbind(y_train_h2o)
            train_frame.set_name(train_frame.ncol - 1, self.label_column)
            train_frame[self.label_column] = train_frame[self.label_column].asfactor()
        else:
            train_frame = X_train_h2o
        
        automl_params = self.config_mapper.get_automl_params()
        
        logger.info(f"Starting H2O AutoML with params: {automl_params}")
        
        self.aml = H2OAutoML(**automl_params)
        self.aml.train(
            y=self.label_column,
            training_frame=train_frame
        )
        
        self.leader_model = self.aml.leader
        
        logger.info(f"H2O AutoML completed. Leader model: {self.leader_model.model_id}")
        logger.info(f"Leader performance: {self.aml.leaderboard.as_data_frame().head(1)}")
        
        return self.aml
    
    def predict(
        self, unfiltered_df: pd.DataFrame, dk, first: bool = False
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Make predictions using trained H2O model.
        
        Args:
            unfiltered_df: Features to predict
            dk: FreqAI data kitchen
            first: Whether this is the first prediction
        
        Returns:
            Tuple of (predictions, do_predict indicator)
        """
        if self.leader_model is None:
            logger.error("Model not trained. Call fit() first.")
            return pd.DataFrame(), pd.DataFrame()
        
        X_test_h2o, _, _, _ = self.data_pipeline.transform(unfiltered_df)
        
        predictions_h2o = self.leader_model.predict(X_test_h2o)
        
        predictions = predictions_h2o.as_data_frame()['predict'].values
        
        pred_df = pd.DataFrame(predictions, columns=["prediction"])
        do_predict = pd.DataFrame(np.ones(len(predictions)), columns=["do_predict"])
        
        return pred_df, do_predict
