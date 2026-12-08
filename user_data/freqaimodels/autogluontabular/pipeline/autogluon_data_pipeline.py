"""
AutoGluonDataPipeline: Custom pipeline replacing DataSieve for AutoGluon integration.

This pipeline orchestrates AutoGluon's feature generators while maintaining
FreqAI's X, y, sample_weight synchronization requirements.
"""

import pandas as pd
import numpy as np
from typing import Any, Dict, List, Optional, Tuple, Union
from autogluon.features.generators import (
    AbstractFeatureGenerator,
    AutoMLPipelineFeatureGenerator,
    PipelineFeatureGenerator,
    BulkFeatureGenerator
)
from autogluon.common.features.feature_metadata import FeatureMetadata


class AutoGluonDataPipeline:
    """
    Data pipeline that replaces FreqAI's DataSieve with AutoGluon's feature
    engineering capabilities while maintaining compatibility with FreqAI's workflow.
    
    This pipeline:
    - Manages feature transformation using AutoGluon's feature generators
    - Maintains synchronization between X, y, and sample_weight
    - Tracks feature names through transformations
    - Supports both AutoGluon and sklearn transformers (via SKLearnFeatureAdapter)
    
    Parameters
    ----------
    feature_generator : AbstractFeatureGenerator, optional
        AutoGluon feature generator to use. If None, uses AutoMLPipelineFeatureGenerator
    enable_autogluon_features : bool, default=True
        Whether to enable AutoGluon's automatic feature engineering
    feature_metadata : FeatureMetadata, optional
        Metadata about feature types
    verbosity : int, default=2
        Logging verbosity level
    
    Examples
    --------
    >>> # Use default AutoGluon pipeline
    >>> pipeline = AutoGluonDataPipeline()
    >>> X_train, y_train, sample_weight = pipeline.fit_transform(
    ...     X_train, y_train, sample_weight
    ... )
    >>> 
    >>> # Custom feature generator with sklearn adapters
    >>> from autogluon.features.generators import PipelineFeatureGenerator
    >>> from autogluontabular.pipeline import SKLearnFeatureAdapter
    >>> from sklearn.preprocessing import StandardScaler
    >>> 
    >>> custom_gen = PipelineFeatureGenerator(generators=[
    ...     SKLearnFeatureAdapter(StandardScaler()),
    ...     AutoMLPipelineFeatureGenerator()
    ... ])
    >>> pipeline = AutoGluonDataPipeline(feature_generator=custom_gen)
    """
    
    def __init__(
        self,
        feature_generator: Optional[AbstractFeatureGenerator] = None,
        enable_autogluon_features: bool = True,
        feature_metadata: Optional[FeatureMetadata] = None,
        verbosity: int = 2
    ):
        self.enable_autogluon_features = enable_autogluon_features
        self.feature_metadata = feature_metadata
        self.verbosity = verbosity
        self._is_fitted = False
        self._feature_names_in: Optional[List[str]] = None
        self._feature_names_out: Optional[List[str]] = None
        
        if feature_generator is None and enable_autogluon_features:
            self.feature_generator = AutoMLPipelineFeatureGenerator(
                enable_numeric_features=True,
                enable_categorical_features=True,
                enable_datetime_features=True,
                enable_text_special_features=False,
                enable_text_ngram_features=False,
                verbosity=verbosity
            )
        else:
            self.feature_generator = feature_generator
    
    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        sample_weight: Optional[np.ndarray] = None,
        feature_list: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, Optional[pd.Series], Optional[np.ndarray], List[str]]:
        """
        Fit the pipeline on training data and transform it.
        
        Parameters
        ----------
        X : pd.DataFrame
            Training features
        y : pd.Series, optional
            Training labels
        sample_weight : np.ndarray, optional
            Sample weights for training
        feature_list : List[str], optional
            List of feature names (if None, uses X.columns)
        
        Returns
        -------
        X_transformed : pd.DataFrame
            Transformed features
        y : pd.Series or None
            Labels (unchanged)
        sample_weight : np.ndarray or None
            Sample weights (unchanged)
        feature_list : List[str]
            Updated feature names after transformation
        """
        if feature_list is None:
            feature_list = list(X.columns)
        
        self._feature_names_in = feature_list
        
        if self.feature_generator is not None:
            X_transformed = self.feature_generator.fit_transform(X=X, y=y)
            
            if isinstance(X_transformed, pd.DataFrame):
                self._feature_names_out = list(X_transformed.columns)
            else:
                X_transformed = pd.DataFrame(
                    X_transformed,
                    index=X.index,
                    columns=[f"feature_{i}" for i in range(X_transformed.shape[1])]
                )
                self._feature_names_out = list(X_transformed.columns)
        else:
            X_transformed = X.copy()
            self._feature_names_out = self._feature_names_in
        
        self._is_fitted = True
        
        return X_transformed, y, sample_weight, self._feature_names_out
    
    def transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        sample_weight: Optional[np.ndarray] = None,
        feature_list: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, Optional[pd.Series], Optional[np.ndarray], List[str]]:
        """
        Transform new data using the fitted pipeline.
        
        Parameters
        ----------
        X : pd.DataFrame
            Features to transform
        y : pd.Series, optional
            Labels (returned unchanged)
        sample_weight : np.ndarray, optional
            Sample weights (returned unchanged)
        feature_list : List[str], optional
            Feature names (if None, uses X.columns)
        
        Returns
        -------
        X_transformed : pd.DataFrame
            Transformed features
        y : pd.Series or None
            Labels (unchanged)
        sample_weight : np.ndarray or None
            Sample weights (unchanged)
        feature_list : List[str]
            Updated feature names after transformation
        """
        if not self._is_fitted:
            raise RuntimeError(
                "Pipeline must be fitted before transform. Call fit_transform first."
            )
        
        if self.feature_generator is not None:
            X_transformed = self.feature_generator.transform(X)
            
            if isinstance(X_transformed, pd.DataFrame):
                feature_names_out = list(X_transformed.columns)
            else:
                X_transformed = pd.DataFrame(
                    X_transformed,
                    index=X.index,
                    columns=self._feature_names_out
                )
                feature_names_out = self._feature_names_out
        else:
            X_transformed = X.copy()
            feature_names_out = self._feature_names_in
        
        return X_transformed, y, sample_weight, feature_names_out
    
    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        **kwargs
    ) -> 'AutoGluonDataPipeline':
        """
        Fit the pipeline on training data without transforming.
        
        Parameters
        ----------
        X : pd.DataFrame
            Training features
        y : pd.Series, optional
            Training labels
        
        Returns
        -------
        self : AutoGluonDataPipeline
            Fitted pipeline
        """
        self._feature_names_in = list(X.columns)
        
        if self.feature_generator is not None:
            X_transformed = self.feature_generator.fit_transform(X=X, y=y)
            if isinstance(X_transformed, pd.DataFrame):
                self._feature_names_out = list(X_transformed.columns)
            else:
                self._feature_names_out = [
                    f"feature_{i}" for i in range(X_transformed.shape[1])
                ]
        else:
            self._feature_names_out = self._feature_names_in
        
        self._is_fitted = True
        return self
    
    def get_feature_names_out(self) -> List[str]:
        """
        Get output feature names after transformation.
        
        Returns
        -------
        List[str]
            List of output feature names
        """
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted first")
        return self._feature_names_out
    
    def get_feature_names_in(self) -> List[str]:
        """
        Get input feature names.
        
        Returns
        -------
        List[str]
            List of input feature names
        """
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted first")
        return self._feature_names_in
    
    @property
    def is_fitted(self) -> bool:
        """Check if pipeline is fitted."""
        return self._is_fitted
    
    def __repr__(self) -> str:
        """String representation."""
        return (
            f"AutoGluonDataPipeline("
            f"enable_autogluon_features={self.enable_autogluon_features}, "
            f"is_fitted={self._is_fitted})"
        )


def create_hybrid_pipeline(
    sklearn_transformers: Optional[List[Any]] = None,
    autogluon_config: Optional[Dict[str, bool]] = None,
    verbosity: int = 2
) -> AutoGluonDataPipeline:
    """
    Create a hybrid pipeline combining sklearn transformers with AutoGluon generators.
    
    This is a convenience function for building custom feature engineering pipelines
    that use both sklearn and AutoGluon capabilities.
    
    Parameters
    ----------
    sklearn_transformers : List[sklearn transformer], optional
        List of sklearn transformers to apply before AutoGluon feature generation
    autogluon_config : Dict[str, bool], optional
        Configuration for AutoMLPipelineFeatureGenerator
    verbosity : int, default=2
        Logging verbosity
    
    Returns
    -------
    AutoGluonDataPipeline
        Configured pipeline
    
    Examples
    --------
    >>> from sklearn.preprocessing import StandardScaler, QuantileTransformer
    >>> from sklearn.decomposition import PCA
    >>> 
    >>> pipeline = create_hybrid_pipeline(
    ...     sklearn_transformers=[
    ...         StandardScaler(),
    ...         PCA(n_components=0.95)
    ...     ],
    ...     autogluon_config={
    ...         'enable_numeric_features': True,
    ...         'enable_categorical_features': True,
    ...         'enable_datetime_features': True
    ...     }
    ... )
    """
    from autogluontabular.pipeline.sklearn_feature_adapter import SKLearnFeatureAdapter
    
    generators = []
    
    if sklearn_transformers:
        for transformer in sklearn_transformers:
            generators.append(SKLearnFeatureAdapter(transformer))
    
    if autogluon_config is None:
        autogluon_config = {
            'enable_numeric_features': True,
            'enable_categorical_features': True,
            'enable_datetime_features': True,
            'enable_text_special_features': False,
            'enable_text_ngram_features': False
        }
    
    autogluon_config['verbosity'] = verbosity
    generators.append(AutoMLPipelineFeatureGenerator(**autogluon_config))
    
    feature_generator = PipelineFeatureGenerator(generators=generators)
    
    return AutoGluonDataPipeline(
        feature_generator=feature_generator,
        verbosity=verbosity
    )
