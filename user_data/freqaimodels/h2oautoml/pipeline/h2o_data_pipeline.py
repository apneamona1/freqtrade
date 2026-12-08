"""
H2O Data Pipeline.

Converts pandas DataFrames to H2OFrames for H2O AutoML operations.
"""

import logging
from typing import Any, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


class H2ODataPipeline:
    """
    Converts pandas DataFrames to H2OFrames for H2O AutoML.
    
    H2O requires its own data format (H2OFrame) which is a columnar,
    in-memory data structure optimized for distributed computing.
    
    Unlike sklearn pipelines, this doesn't perform feature engineering
    since H2O handles preprocessing internally.
    """
    
    def __init__(self, verbosity: int = 2):
        """
        Initialize data pipeline.
        
        Args:
            verbosity: Logging verbosity level (0-3)
        """
        self.verbosity = verbosity
        self.feature_names: Optional[List[str]] = None
    
    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        sample_weight: Optional[pd.Series] = None,
        feature_list: Optional[List[str]] = None
    ) -> Tuple[Any, Any, Any, List[str]]:
        """
        Convert pandas DataFrame to H2OFrame.
        
        Args:
            X: Feature DataFrame
            y: Target Series (optional)
            sample_weight: Sample weights (optional, not used by H2O AutoML)
            feature_list: List of feature names to use (optional)
        
        Returns:
            Tuple of (X_h2o, y_h2o, sample_weight, feature_names)
        """
        import h2o
        
        if self.verbosity >= 2:
            logger.info(f"Converting pandas DataFrame to H2OFrame: {X.shape}")
        
        self.feature_names = list(X.columns) if feature_list is None else feature_list
        
        if y is not None:
            data = X.copy()
            data['target'] = y
            
            h2o_frame = h2o.H2OFrame(data)
            
            y_h2o = h2o_frame['target']
            X_h2o = h2o_frame.drop('target')
        else:
            h2o_frame = h2o.H2OFrame(X)
            X_h2o = h2o_frame
            y_h2o = None
        
        if self.verbosity >= 2:
            logger.info(f"H2OFrame created: {X_h2o.shape}")
        
        return X_h2o, y_h2o, sample_weight, self.feature_names
    
    def transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        sample_weight: Optional[pd.Series] = None,
        feature_list: Optional[List[str]] = None
    ) -> Tuple[Any, Any, Any, List[str]]:
        """
        Convert pandas DataFrame to H2OFrame.
        
        For H2O, transform is the same as fit_transform since no
        fitting is required (H2O handles preprocessing internally).
        
        Args:
            X: Feature DataFrame
            y: Target Series (optional)
            sample_weight: Sample weights (optional)
            feature_list: List of feature names to use (optional)
        
        Returns:
            Tuple of (X_h2o, y_h2o, sample_weight, feature_names)
        """
        return self.fit_transform(X, y, sample_weight, feature_list)
