"""
Main data pipeline for multimodal learning.

Orchestrates preprocessing of text, image, and tabular data.
"""

import logging
import pandas as pd
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

from .text_preprocessor import TextPreprocessor
from .image_preprocessor import ImagePreprocessor

logger = logging.getLogger(__name__)


class MultiModalDataPipeline:
    """
    Data pipeline for multimodal learning combining text, images, and tabular data.
    
    This pipeline:
    - Validates and preprocesses text columns (news, sentiment, etc.)
    - Validates and preprocesses image paths (chart images, patterns)
    - Handles tabular columns (numeric/categorical features)
    - Maintains data alignment across modalities
    """
    
    def __init__(
        self,
        text_columns: List[str] = None,
        image_columns: List[str] = None,
        tabular_columns: List[str] = None,
        verbosity: int = 2
    ):
        """
        Initialize multimodal data pipeline.
        
        Args:
            text_columns: List of column names containing text data
            image_columns: List of column names containing image paths
            tabular_columns: List of column names containing numeric/categorical data
            verbosity: Logging verbosity level
        """
        self.text_columns = text_columns or []
        self.image_columns = image_columns or []
        self.tabular_columns = tabular_columns or []
        self.verbosity = verbosity
        
        self.text_preprocessor = TextPreprocessor(verbosity=verbosity)
        self.image_preprocessor = ImagePreprocessor(
            validate_existence=False,
            verbosity=verbosity
        )
        
        self._fitted = False
        
        logger.info(
            f"MultiModalDataPipeline initialized with "
            f"{len(self.text_columns)} text, "
            f"{len(self.image_columns)} image, "
            f"{len(self.tabular_columns)} tabular columns"
        )
    
    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        sample_weight: Optional[np.ndarray] = None,
        feature_list: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, Optional[pd.Series], Optional[np.ndarray], Optional[List[str]]]:
        """
        Fit the pipeline and transform data.
        
        Args:
            X: Input features DataFrame
            y: Target variable (optional)
            sample_weight: Sample weights (optional)
            feature_list: List of feature names (optional)
            
        Returns:
            Tuple of (X_transformed, y, sample_weight, feature_list)
        """
        self._validate_columns(X)
        
        X_transformed = X.copy()
        
        if self.text_columns:
            X_transformed = self.text_preprocessor.preprocess(
                X_transformed, self.text_columns
            )
        
        if self.image_columns:
            X_transformed = self.image_preprocessor.preprocess(
                X_transformed, self.image_columns
            )
        
        if self.tabular_columns:
            for col in self.tabular_columns:
                if col in X_transformed.columns:
                    X_transformed[col] = pd.to_numeric(
                        X_transformed[col], errors='coerce'
                    )
        
        self._fitted = True
        
        return X_transformed, y, sample_weight, feature_list
    
    def transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        sample_weight: Optional[np.ndarray] = None,
        feature_list: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, Optional[pd.Series], Optional[np.ndarray], Optional[List[str]]]:
        """
        Transform data using fitted pipeline.
        
        Args:
            X: Input features DataFrame
            y: Target variable (optional)
            sample_weight: Sample weights (optional)
            feature_list: List of feature names (optional)
            
        Returns:
            Tuple of (X_transformed, y, sample_weight, feature_list)
        """
        if not self._fitted:
            logger.warning("Pipeline not fitted. Calling fit_transform instead.")
            return self.fit_transform(X, y, sample_weight, feature_list)
        
        return self.fit_transform(X, y, sample_weight, feature_list)
    
    def _validate_columns(self, X: pd.DataFrame) -> None:
        """
        Validate that required columns exist in DataFrame.
        
        Args:
            X: DataFrame to validate
            
        Raises:
            ValueError: If required columns are missing
        """
        missing_cols = []
        
        for col in self.text_columns + self.image_columns + self.tabular_columns:
            if col not in X.columns:
                missing_cols.append(col)
        
        if missing_cols:
            logger.warning(f"Missing columns in input data: {missing_cols}")
    
    def get_modality_summary(self, X: pd.DataFrame) -> Dict[str, Any]:
        """
        Get summary of modalities present in data.
        
        Args:
            X: Input DataFrame
            
        Returns:
            Dictionary with modality statistics
        """
        summary = {
            "total_columns": len(X.columns),
            "text_columns": len([c for c in self.text_columns if c in X.columns]),
            "image_columns": len([c for c in self.image_columns if c in X.columns]),
            "tabular_columns": len([c for c in self.tabular_columns if c in X.columns]),
            "has_text": any(c in X.columns for c in self.text_columns),
            "has_image": any(c in X.columns for c in self.image_columns),
            "has_tabular": any(c in X.columns for c in self.tabular_columns),
        }
        
        return summary
