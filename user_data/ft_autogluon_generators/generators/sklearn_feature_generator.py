import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union
from autogluon.features.generators import AbstractFeatureGenerator
from autogluon.common.features.types import R_FLOAT, R_INT

from sklearn.preprocessing import PowerTransformer, QuantileTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.preprocessing import PolynomialFeatures


class SklearnFeatureGenerator(AbstractFeatureGenerator):
    """
    Custom AutoGluon Feature Generator that integrates Scikit-Learn modules for:
    - Feature Engineering (PolynomialFeatures, interactions)
    - Data Transformations (PowerTransformer, QuantileTransformer, log/sqrt)
    - Dimensionality Reduction (PCA, TruncatedSVD, SelectKBest)
    
    This generator assumes that AutoGluon has already handled:
    - Data cleaning
    - Encoding (categorical -> numerical)
    - Basic scaling
    
    Parameters
    ----------
    enable_polynomial : bool, default=False
        Enable polynomial feature generation
    polynomial_degree : int, default=2
        Degree for polynomial features
    polynomial_interaction_only : bool, default=False
        If True, only interaction features are produced (no powers)
    
    enable_power_transform : bool, default=False
        Enable PowerTransformer (Yeo-Johnson or Box-Cox)
    power_transform_method : str, default='yeo-johnson'
        Method for power transform ('yeo-johnson' or 'box-cox')
    
    enable_quantile_transform : bool, default=False
        Enable QuantileTransformer
    quantile_n_quantiles : int, default=1000
        Number of quantiles for QuantileTransformer
    quantile_output_distribution : str, default='uniform'
        Output distribution ('uniform' or 'normal')
    
    enable_log_transform : bool, default=False
        Enable log(1+x) transformation for skewed features
    enable_sqrt_transform : bool, default=False
        Enable sqrt transformation for skewed features
    
    enable_pca : bool, default=False
        Enable PCA dimensionality reduction
    pca_n_components : Union[int, float, str], default=0.95
        Number of components or variance to preserve
    
    enable_svd : bool, default=False
        Enable Truncated SVD
    svd_n_components : int, default=50
        Number of SVD components
    
    enable_select_k_best : bool, default=False
        Enable SelectKBest feature selection
    select_k : Union[int, str], default='all'
        Number of top features to select or 'all'
    
    max_features_for_polynomial : int, default=20
        Maximum input features before disabling polynomial (to prevent explosion)
    
    verbosity : int, default=2
        Logging verbosity level
    """
    
    def __init__(
        self,
        enable_polynomial: bool = False,
        polynomial_degree: int = 2,
        polynomial_interaction_only: bool = False,
        enable_power_transform: bool = False,
        power_transform_method: str = 'yeo-johnson',
        enable_quantile_transform: bool = False,
        quantile_n_quantiles: int = 1000,
        quantile_output_distribution: str = 'uniform',
        enable_log_transform: bool = False,
        enable_sqrt_transform: bool = False,
        enable_pca: bool = False,
        pca_n_components: Union[int, float, str] = 0.95,
        enable_svd: bool = False,
        svd_n_components: int = 50,
        enable_select_k_best: bool = False,
        select_k: Union[int, str] = 'all',
        select_k_score_func: str = 'auto',
        max_features_for_polynomial: int = 20,
        **kwargs
    ):
        super().__init__(**kwargs)
        
        self.enable_polynomial = enable_polynomial
        self.polynomial_degree = polynomial_degree
        self.polynomial_interaction_only = polynomial_interaction_only
        
        self.enable_power_transform = enable_power_transform
        self.power_transform_method = power_transform_method
        
        self.enable_quantile_transform = enable_quantile_transform
        self.quantile_n_quantiles = quantile_n_quantiles
        self.quantile_output_distribution = quantile_output_distribution
        
        self.enable_log_transform = enable_log_transform
        self.enable_sqrt_transform = enable_sqrt_transform
        
        self.enable_pca = enable_pca
        self.pca_n_components = pca_n_components
        
        self.enable_svd = enable_svd
        self.svd_n_components = svd_n_components
        
        self.enable_select_k_best = enable_select_k_best
        self.select_k = select_k
        self.select_k_score_func = select_k_score_func
        
        self.max_features_for_polynomial = max_features_for_polynomial
        
        self._fitted_transformers: Dict[str, Any] = {}
        self._feature_names_out: List[str] = []
        self._numeric_features: List[str] = []
        self._skewed_features: List[str] = []
        self._y_stored = None
    
    def _fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None, **kwargs):
        """
        Fit the sklearn transformers and transform the data.
        
        Parameters
        ----------
        X : pd.DataFrame
            Input features (already cleaned, encoded, scaled by AutoGluon)
        y : pd.Series, optional
            Target variable (used for supervised feature selection)
        
        Returns
        -------
        tuple
            (X_transformed, type_family_groups_special)
            - X_transformed: Transformed DataFrame
            - type_family_groups_special: Dict mapping special type names to column lists (empty for sklearn transformations)
        """
        X_transformed = X.copy()
        self._y_stored = y
        
        self._numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(self._numeric_features) == 0:
            if self.verbosity >= 2:
                print("SklearnFeatureGenerator: No numeric features found, returning input unchanged")
            return X_transformed, {}
        
        X_numeric = X[self._numeric_features]
        
        if self.enable_polynomial and len(self._numeric_features) <= self.max_features_for_polynomial:
            X_numeric = self._apply_polynomial_features(X_numeric, fit=True)
        
        if self.enable_power_transform:
            X_numeric = self._apply_power_transform(X_numeric, fit=True)
        
        if self.enable_quantile_transform:
            X_numeric = self._apply_quantile_transform(X_numeric, fit=True)
        
        if self.enable_log_transform:
            X_numeric = self._apply_log_transform(X_numeric, fit=True)
        
        if self.enable_sqrt_transform:
            X_numeric = self._apply_sqrt_transform(X_numeric, fit=True)
        
        if self.enable_pca:
            X_numeric = self._apply_pca(X_numeric, fit=True)
        
        if self.enable_svd:
            X_numeric = self._apply_svd(X_numeric, fit=True)
        
        if self.enable_select_k_best and y is not None:
            X_numeric = self._apply_select_k_best(X_numeric, y, fit=True)
        
        non_numeric_cols = [col for col in X.columns if col not in self._numeric_features]
        if non_numeric_cols:
            X_transformed = pd.concat([X[non_numeric_cols], X_numeric], axis=1)
        else:
            X_transformed = X_numeric
        
        self._feature_names_out = X_transformed.columns.tolist()
        
        if self.verbosity >= 2:
            print(f"SklearnFeatureGenerator: Transformed {X.shape[1]} -> {X_transformed.shape[1]} features")
        
        return X_transformed, {}
    
    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted transformers.
        
        Parameters
        ----------
        X : pd.DataFrame
            Input features to transform
        
        Returns
        -------
        pd.DataFrame
            Transformed features
        """
        if len(self._numeric_features) == 0:
            return X.copy()
        
        X_transformed = X.copy()
        X_numeric = X[self._numeric_features]
        
        if self.enable_polynomial and 'polynomial' in self._fitted_transformers:
            X_numeric = self._apply_polynomial_features(X_numeric, fit=False)
        
        if self.enable_power_transform and 'power' in self._fitted_transformers:
            X_numeric = self._apply_power_transform(X_numeric, fit=False)
        
        if self.enable_quantile_transform and 'quantile' in self._fitted_transformers:
            X_numeric = self._apply_quantile_transform(X_numeric, fit=False)
        
        if self.enable_log_transform and 'log_features' in self._fitted_transformers:
            X_numeric = self._apply_log_transform(X_numeric, fit=False)
        
        if self.enable_sqrt_transform and 'sqrt_features' in self._fitted_transformers:
            X_numeric = self._apply_sqrt_transform(X_numeric, fit=False)
        
        if self.enable_pca and 'pca' in self._fitted_transformers:
            X_numeric = self._apply_pca(X_numeric, fit=False)
        
        if self.enable_svd and 'svd' in self._fitted_transformers:
            X_numeric = self._apply_svd(X_numeric, fit=False)
        
        if self.enable_select_k_best and 'select_k_best' in self._fitted_transformers:
            X_numeric = self._apply_select_k_best(X_numeric, y=None, fit=False)
        
        non_numeric_cols = [col for col in X.columns if col not in self._numeric_features]
        if non_numeric_cols:
            X_transformed = pd.concat([X[non_numeric_cols], X_numeric], axis=1)
        else:
            X_transformed = X_numeric
        
        return X_transformed
    
    def _apply_polynomial_features(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Apply polynomial feature generation"""
        if fit:
            poly = PolynomialFeatures(
                degree=self.polynomial_degree,
                interaction_only=self.polynomial_interaction_only,
                include_bias=False
            )
            X_poly = poly.fit_transform(X)
            self._fitted_transformers['polynomial'] = poly
            feature_names = poly.get_feature_names_out(X.columns)
        else:
            poly = self._fitted_transformers['polynomial']
            X_poly = poly.transform(X)
            feature_names = poly.get_feature_names_out(X.columns)
        
        return pd.DataFrame(X_poly, columns=feature_names, index=X.index)
    
    def _apply_power_transform(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Apply PowerTransformer (Yeo-Johnson or Box-Cox)"""
        if fit:
            transformer = PowerTransformer(method=self.power_transform_method, standardize=False)
            X_transformed = transformer.fit_transform(X)
            self._fitted_transformers['power'] = transformer
        else:
            transformer = self._fitted_transformers['power']
            X_transformed = transformer.transform(X)
        
        feature_names = [f"{col}_power" for col in X.columns]
        return pd.DataFrame(X_transformed, columns=feature_names, index=X.index)
    
    def _apply_quantile_transform(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Apply QuantileTransformer"""
        if fit:
            transformer = QuantileTransformer(
                n_quantiles=min(self.quantile_n_quantiles, len(X)),
                output_distribution=self.quantile_output_distribution,
                random_state=42
            )
            X_transformed = transformer.fit_transform(X)
            self._fitted_transformers['quantile'] = transformer
        else:
            transformer = self._fitted_transformers['quantile']
            X_transformed = transformer.transform(X)
        
        feature_names = [f"{col}_quantile" for col in X.columns]
        return pd.DataFrame(X_transformed, columns=feature_names, index=X.index)
    
    def _apply_log_transform(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Apply log(1+x) transformation to skewed features"""
        if fit:
            skewed_features = []
            for col in X.columns:
                if X[col].min() >= 0:
                    skewness = X[col].skew()
                    if abs(skewness) > 0.5:
                        skewed_features.append(col)
            self._fitted_transformers['log_features'] = skewed_features
        else:
            skewed_features = self._fitted_transformers['log_features']
        
        X_result = X.copy()
        for col in skewed_features:
            X_result[f"{col}_log"] = np.log1p(X[col])
        
        return X_result
    
    def _apply_sqrt_transform(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Apply sqrt transformation to skewed features"""
        if fit:
            skewed_features = []
            for col in X.columns:
                if X[col].min() >= 0:
                    skewness = X[col].skew()
                    if abs(skewness) > 0.5:
                        skewed_features.append(col)
            self._fitted_transformers['sqrt_features'] = skewed_features
        else:
            skewed_features = self._fitted_transformers['sqrt_features']
        
        X_result = X.copy()
        for col in skewed_features:
            X_result[f"{col}_sqrt"] = np.sqrt(X[col])
        
        return X_result
    
    def _apply_pca(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Apply PCA dimensionality reduction"""
        if fit:
            pca = PCA(n_components=self.pca_n_components, random_state=42)
            X_pca = pca.fit_transform(X)
            self._fitted_transformers['pca'] = pca
            n_components = pca.n_components_
        else:
            pca = self._fitted_transformers['pca']
            X_pca = pca.transform(X)
            n_components = pca.n_components_
        
        feature_names = [f"pca_{i}" for i in range(n_components)]
        return pd.DataFrame(X_pca, columns=feature_names, index=X.index)
    
    def _apply_svd(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Apply Truncated SVD dimensionality reduction"""
        n_components = min(self.svd_n_components, min(X.shape) - 1)
        
        if fit:
            svd = TruncatedSVD(n_components=n_components, random_state=42)
            X_svd = svd.fit_transform(X)
            self._fitted_transformers['svd'] = svd
        else:
            svd = self._fitted_transformers['svd']
            X_svd = svd.transform(X)
        
        feature_names = [f"svd_{i}" for i in range(n_components)]
        return pd.DataFrame(X_svd, columns=feature_names, index=X.index)
    
    def _apply_select_k_best(self, X: pd.DataFrame, y: Optional[pd.Series] = None, fit: bool = False) -> pd.DataFrame:
        """Apply SelectKBest feature selection"""
        if fit:
            if y is None:
                return X
            
            if self.select_k_score_func == 'auto':
                if y.dtype == 'object' or len(y.unique()) < 20:
                    score_func = f_classif
                else:
                    score_func = f_regression
            elif self.select_k_score_func == 'f_classif':
                score_func = f_classif
            else:
                score_func = f_regression
            
            k = self.select_k if self.select_k != 'all' else X.shape[1]
            k = min(k, X.shape[1])
            
            selector = SelectKBest(score_func=score_func, k=k)
            X_selected = selector.fit_transform(X, y)
            self._fitted_transformers['select_k_best'] = selector
            
            selected_mask = selector.get_support()
            selected_features = X.columns[selected_mask].tolist()
        else:
            selector = self._fitted_transformers['select_k_best']
            X_selected = selector.transform(X)
            selected_mask = selector.get_support()
            selected_features = X.columns[selected_mask].tolist()
        
        return pd.DataFrame(X_selected, columns=selected_features, index=X.index)
    
    @staticmethod
    def get_default_infer_features_in_args() -> dict:
        """Specify that this generator works with numeric features"""
        return dict(valid_raw_types=[R_FLOAT, R_INT])
