"""
AutoGluonMultimodalClassifier: FreqAI model for multimodal classification.

Handles tabular, text, and image data for directional prediction.
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Any, Dict, Tuple, Optional

logger = logging.getLogger(__name__)


class AutoGluonMultimodalClassifier:
    """
    AutoGluon MultiModal classification for FreqAI.
    
    Supports:
    - Tabular features (RSI, MACD, volume, etc.)
    - Text features (news headlines, social media sentiment)
    - Image features (chart patterns, candlestick images)
    
    Note: Requires GPU for reasonable training time.
    MultiModalPredictor uses deep learning (transformers, CNNs) which is
    much slower than tabular models but can capture complex patterns across
    different data types.
    """
    
    def __init__(self, **kwargs):
        """
        Initialize AutoGluonMultimodalClassifier.
        
        Args:
            **kwargs: Configuration parameters passed from FreqAI
        """
        self.config = kwargs
        self.predictor: Optional[Any] = None
        self.label_column = "target"
        
        freqai_config = self.config.get("freqai", {})
        
        try:
            from ..utils import MultimodalConfigMapper
            from ..pipeline import MultiModalDataPipeline
            
            self.config_mapper = MultimodalConfigMapper(
                freqai_config,
                problem_type="binary"
            )
            
            modality_config = self.config_mapper.get_modality_config()
            self.data_pipeline = MultiModalDataPipeline(
                text_columns=modality_config.get("text", []),
                image_columns=modality_config.get("image", []),
                tabular_columns=modality_config.get("tabular", []),
                verbosity=self.config_mapper.multimodal_params.get("verbosity", 2)
            )
            
            logger.info("AutoGluonMultimodalClassifier initialized successfully")
            
        except ImportError as e:
            logger.error(f"Failed to import ag_multimodal modules: {e}")
            raise
    
    def train(self, unfiltered_df: pd.DataFrame, pair: str, dk: Any) -> Any:
        """
        Train the multimodal classification model.
        
        Args:
            unfiltered_df: Raw input dataframe
            pair: Trading pair
            dk: FreqAI data kitchen object
            
        Returns:
            Trained model
        """
        logger.info(f"Training AutoGluonMultimodalClassifier for {pair}")
        
        data_dictionary = dk.make_train_test_datasets(
            unfiltered_df.loc[dk.feature_pipeline.index]
        )
        
        model = self.fit(data_dictionary, dk)
        
        return model
    
    def fit(self, data_dictionary: Dict[str, Any], dk: Any) -> Any:
        """
        Fit the MultiModalPredictor to training data.
        
        Supports continual learning: if enabled and a model exists,
        continues training from the saved model instead of starting fresh.
        
        Args:
            data_dictionary: Dictionary containing train/test data
            dk: FreqAI data kitchen object
            
        Returns:
            Trained predictor
        """
        try:
            from autogluon.multimodal import MultiModalPredictor
            from ..utils import AutoGluonModelPersistence
        except ImportError:
            raise ImportError(
                "AutoGluon multimodal not installed. "
                "Install with: pip install autogluon.multimodal torch transformers timm"
            )
        
        X_train = data_dictionary["train_features"]
        y_train = data_dictionary["train_labels"]
        
        X_train, y_train, _, _ = self.data_pipeline.fit_transform(X_train, y_train)
        
        train_data = X_train.copy()
        train_data[self.label_column] = y_train.astype(int)
        
        init_params = self.config_mapper.get_predictor_init_params()
        fit_params = self.config_mapper.get_fit_params()
        
        continual_learning = self.config_mapper.is_continual_learning_enabled()
        model_path = Path(dk.data_path) / f"{dk.model_filename}_model"
        
        if continual_learning and AutoGluonModelPersistence.model_exists(model_path):
            logger.info(f"Continual learning enabled. Loading existing model from {model_path}")
            try:
                self.predictor = AutoGluonModelPersistence.load_model(model_path)
                logger.info("Continuing training from existing model")
                
                self.predictor.fit(
                    train_data=train_data,
                    **fit_params
                )
                
                logger.info("Continual learning update completed")
            except Exception as e:
                logger.warning(f"Failed to load model for continual learning: {e}")
                logger.info("Starting fresh training instead")
                self.predictor = MultiModalPredictor(**init_params)
                self.predictor.fit(train_data=train_data, **fit_params)
        else:
            if continual_learning:
                logger.info("Continual learning enabled but no existing model found. Training from scratch.")
            
            logger.info(f"Initializing MultiModalPredictor with params: {init_params}")
            self.predictor = MultiModalPredictor(**init_params)
            
            logger.info(f"Fitting model with params: {fit_params}")
            logger.info(f"Training data shape: {train_data.shape}")
            
            self.predictor.fit(
                train_data=train_data,
                **fit_params
            )
            
            logger.info("MultiModalPredictor training completed")
        
        return self.predictor
    
    def predict(
        self,
        unfiltered_df: pd.DataFrame,
        dk: Any,
        first: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate predictions using the trained model.
        
        Args:
            unfiltered_df: Raw input dataframe
            dk: FreqAI data kitchen object
            first: Whether this is the first prediction
            
        Returns:
            Tuple of (predictions, do_predict_mask)
        """
        if self.predictor is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        X = unfiltered_df[dk.feature_pipeline.columns]
        
        X_transformed, _, _, _ = self.data_pipeline.transform(X)
        
        predictions = self.predictor.predict(X_transformed)
        
        if isinstance(predictions, pd.Series):
            predictions = predictions.values
        
        do_predict = np.ones(len(predictions))
        
        return predictions, do_predict
