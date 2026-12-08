"""
SKLearnFeatureAdapter: Bridge between sklearn transformers and AutoGluon feature generators.

This adapter allows sklearn transformers to work seamlessly within AutoGluon's
feature engineering pipeline while maintaining compatibility with FreqAI's workflow.
"""

import pandas as pd
import numpy as np
from typing import Any, Dict, Optional, List, Union
from sklearn.base import BaseEstimator, TransformerMixin
from autogluon.features.generators import AbstractFeatureGenerator


class SKLearnFeatureAdapter(AbstractFeatureGenerator):
    """
    Adapter class that wraps sklearn transformers to work with AutoGluon's
    feature generator interface.
    
    This allows sklearn preprocessing tools (StandardScaler, QuantileTransformer,
    PCA, etc.) to be integrated into AutoGluon's feature engineering pipeline.
    
    Parameters
    ----------
    sklearn_transformer : sklearn transformer
        Any sklearn transformer with fit() and transform() methods
    name : str, optional
        Name for this feature generator step
    **kwargs : dict
        Additional parameters passed to AbstractFeatureGenerator
    
    Examples
    --------
    >>> from sklearn.preprocessing import StandardScaler, QuantileTransformer
    >>> from sklearn.decomposition import PCA
    >>> 
    >>> # Wrap StandardScaler
    >>> scaler_adapter = SKLearnFeatureAdapter(
    ...     sklearn_transformer=StandardScaler(),
    ...     name='standard_scaler'
    ... )
    >>> 
    >>> # Wrap QuantileTransformer
    >>> quantile_adapter = SKLearnFeatureAdapter(
    ...     sklearn_transformer=QuantileTransformer(output_distribution='normal'),
    ...     name='quantile_transformer'
    ... )
    >>> 
    >>> # Wrap PCA
    >>> pca_adapter = SKLearnFeatureAdapter(
    ...     sklearn_transformer=PCA(n_components=0.95),
    ...     name='pca'
    ... )
    """
    
    def __init__(
        self,
        sklearn_transformer: Union[BaseEstimator, TransformerMixin],
        name: Optional[str] = None,
        **kwargs
    ):
        if name is None:
            name = sklearn_transformer.__class__.__name__
        
        super().__init__(**kwargs)
        self.sklearn_transformer = sklearn_transformer
        self.name = name
        self._feature_names_in: Optional[List[str]] = None
        self._feature_names_out: Optional[List[str]] = None
    
    def _fit_transform(self, X: pd.DataFrame, **kwargs):
        """
        Fit the sklearn transformer and transform the data.
        
        Parameters
        ----------
        X : pd.DataFrame
            Input features
        
        Returns
        -------
        tuple
            (Transformed features DataFrame, None)
        """
        self._feature_names_in = list(X.columns)
        
        X_transformed = self.sklearn_transformer.fit_transform(X)
        
        return self._create_output_dataframe(X, X_transformed), None
    
    def _transform(self, X: pd.DataFrame):
        """
        Transform the data using the fitted sklearn transformer.
        
        Parameters
        ----------
        X : pd.DataFrame
            Input features
        
        Returns
        -------
        tuple
            (Transformed features DataFrame, None)
        """
        X_transformed = self.sklearn_transformer.transform(X)
        
        return self._create_output_dataframe(X, X_transformed), None
    
    def _create_output_dataframe(
        self, 
        X_original: pd.DataFrame, 
        X_transformed: np.ndarray
    ) -> pd.DataFrame:
        """
        Create output DataFrame with appropriate column names.
        
        Handles cases where sklearn transformer changes the number of features
        (e.g., PCA, feature selection).
        
        Parameters
        ----------
        X_original : pd.DataFrame
            Original input DataFrame
        X_transformed : np.ndarray
            Transformed numpy array from sklearn
        
        Returns
        -------
        pd.DataFrame
            Transformed data as DataFrame with proper column names
        """
        if isinstance(X_transformed, pd.DataFrame):
            return X_transformed
        
        if hasattr(self.sklearn_transformer, 'get_feature_names_out'):
            try:
                feature_names = self.sklearn_transformer.get_feature_names_out(
                    self._feature_names_in
                )
                self._feature_names_out = list(feature_names)
            except Exception:
                feature_names = self._generate_feature_names(X_transformed.shape[1])
        else:
            feature_names = self._generate_feature_names(X_transformed.shape[1])
        
        df_transformed = pd.DataFrame(
            X_transformed,
            index=X_original.index,
            columns=feature_names
        )
        
        return df_transformed
    
    def _generate_feature_names(self, n_features: int) -> List[str]:
        """
        Generate feature names when transformer doesn't provide them.
        
        Parameters
        ----------
        n_features : int
            Number of output features
        
        Returns
        -------
        List[str]
            Generated feature names
        """
        if n_features == len(self._feature_names_in):
            self._feature_names_out = self._feature_names_in
            return self._feature_names_in
        else:
            self._feature_names_out = [
                f"{self.name}_feature_{i}" for i in range(n_features)
            ]
            return self._feature_names_out
    
    @staticmethod
    def get_default_infer_features_in_args() -> Dict[str, Any]:
        """
        Define which feature types this generator accepts.
        
        By default, accept all numeric features (int, float).
        
        Returns
        -------
        Dict[str, Any]
            Configuration for feature type inference
        """
        from autogluon.common.features.types import R_INT, R_FLOAT
        return dict(valid_raw_types=[R_INT, R_FLOAT])
    
    def _more_tags(self) -> Dict[str, Any]:
        """
        Additional tags for the feature generator.
        
        Returns
        -------
        Dict[str, Any]
            Tags dictionary
        """
        return {
            'allow_nan': getattr(self.sklearn_transformer, 'allow_nan', False),
            'sklearn_transformer': self.sklearn_transformer.__class__.__name__
        }
    
    def __repr__(self) -> str:
        """String representation of the adapter."""
        return (
            f"SKLearnFeatureAdapter("
            f"transformer={self.sklearn_transformer.__class__.__name__}, "
            f"name='{self.name}')"
        )


class SKLearnPipelineAdapter(AbstractFeatureGenerator):
    """
    Adapter for sklearn Pipeline objects to work with AutoGluon.
    
    This allows complete sklearn pipelines to be integrated into AutoGluon's
    feature engineering workflow.
    
    Parameters
    ----------
    sklearn_pipeline : sklearn.pipeline.Pipeline
        Sklearn pipeline object
    name : str, optional
        Name for this feature generator
    **kwargs : dict
        Additional parameters
    
    Examples
    --------
    >>> from sklearn.pipeline import Pipeline
    >>> from sklearn.preprocessing import StandardScaler
    >>> from sklearn.decomposition import PCA
    >>> 
    >>> sklearn_pipe = Pipeline([
    ...     ('scaler', StandardScaler()),
    ...     ('pca', PCA(n_components=0.95))
    ... ])
    >>> 
    >>> adapter = SKLearnPipelineAdapter(
    ...     sklearn_pipeline=sklearn_pipe,
    ...     name='sklearn_preprocessing'
    ... )
    """
    
    def __init__(
        self,
        sklearn_pipeline,
        name: Optional[str] = None,
        **kwargs
    ):
        if name is None:
            name = 'sklearn_pipeline'
        
        super().__init__(**kwargs)
        self.sklearn_pipeline = sklearn_pipeline
        self.name = name
        self._feature_names_in: Optional[List[str]] = None
    
    def _fit_transform(self, X: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Fit and transform using sklearn pipeline."""
        self._feature_names_in = list(X.columns)
        X_transformed = self.sklearn_pipeline.fit_transform(X)
        
        return self._create_output_dataframe(X, X_transformed)
    
    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform using fitted sklearn pipeline."""
        X_transformed = self.sklearn_pipeline.transform(X)
        
        return self._create_output_dataframe(X, X_transformed)
    
    def _create_output_dataframe(
        self, 
        X_original: pd.DataFrame, 
        X_transformed: np.ndarray
    ) -> pd.DataFrame:
        """Create output DataFrame with appropriate column names."""
        if isinstance(X_transformed, pd.DataFrame):
            return X_transformed
        
        final_step = self.sklearn_pipeline.steps[-1][1]
        
        if hasattr(final_step, 'get_feature_names_out'):
            try:
                feature_names = final_step.get_feature_names_out(
                    self._feature_names_in
                )
            except Exception:
                feature_names = [
                    f"{self.name}_feature_{i}" 
                    for i in range(X_transformed.shape[1])
                ]
        else:
            n_features = X_transformed.shape[1]
            if n_features == len(self._feature_names_in):
                feature_names = self._feature_names_in
            else:
                feature_names = [
                    f"{self.name}_feature_{i}" for i in range(n_features)
                ]
        
        return pd.DataFrame(
            X_transformed,
            index=X_original.index,
            columns=feature_names
        )
    
    @staticmethod
    def get_default_infer_features_in_args() -> Dict[str, Any]:
        """Define which feature types this generator accepts."""
        from autogluon.common.features.types import R_INT, R_FLOAT
        return dict(valid_raw_types=[R_INT, R_FLOAT])
    
    def __repr__(self) -> str:
        """String representation."""
        return f"SKLearnPipelineAdapter(name='{self.name}')"
