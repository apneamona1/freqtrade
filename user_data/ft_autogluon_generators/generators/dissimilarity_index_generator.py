import numpy as np
import pandas as pd
from typing import Optional, Literal
import logging
from autogluon.features.generators import AbstractFeatureGenerator
from autogluon.common.features.types import R_FLOAT, R_INT
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.preprocessing import StandardScaler
from joblib import parallel_backend

logger = logging.getLogger(__name__)


class DissimilarityIndexFeatureGenerator(AbstractFeatureGenerator):
    """
    Compute Dissimilarity Index (DI) for outlier detection and uncertainty quantification.
    
    Based on the Datasieve library approach used in FreqAI for outlier removal.
    The DI quantifies how unusual a data point is compared to the training distribution
    by measuring normalized distances in feature space.
    
    Methodology:
    1. Fit: Compute pairwise distances in training data, store avg_mean_dist
    2. Transform: Calculate min distance from each point to training points
    3. DI = min_distance / avg_mean_dist
    
    Interpretation:
    - DI ≈ 1: Point is typical (average distance from training data)
    - DI > 1: Point is unusual/outlier (far from training distribution)
    - DI < 1: Point is very typical (close to training distribution)
    
    Three Operating Modes:
    
    1. 'add_feature' (default): Add DI score as new feature
       - Preserves all data
       - Lets models learn to handle high-DI points
       - Best for uncertainty quantification
    
    2. 'flag_outliers': Add binary outlier flag
       - 1 = inlier (DI < threshold)
       - 0 = outlier (DI >= threshold)
       - Simple categorical feature
    
    3. 'remove_outliers': Filter out outlier rows
       - Similar to Datasieve behavior
       - Actually removes high-DI samples
       - Cleanest training data
       - **IMPORTANT**: This mode has limitations when used with AutoGluon's
         TabularPredictor.fit() because the feature generator API does not
         support filtering labels. Use 'add_feature' or 'flag_outliers' modes
         for AutoGluon integration, or use remove_outliers in standalone mode.
    
    **Recommended Usage with AutoGluon**:
    - Use 'add_feature' or 'flag_outliers' modes with TabularPredictor
    - These modes preserve row counts and work seamlessly with AutoGluon
    - 'remove_outliers' mode is best for standalone preprocessing
    
    Parameters
    ----------
    mode : str, default='add_feature'
        Operating mode: 'add_feature', 'flag_outliers', or 'remove_outliers'
    
    di_threshold : float, default=1.0
        Threshold for outlier detection. Points with DI >= threshold are outliers.
        - Lower values (e.g., 0.5): More aggressive filtering
        - 1.0: Standard threshold (remove points 1x avg distance away)
        - Higher values (e.g., 2.0): Only remove extreme outliers
    
    distance_metric : str, default='euclidean'
        Distance metric to use: 'euclidean', 'manhattan', 'cosine', 'chebyshev'
    
    normalize_features : bool, default=True
        Whether to normalize features before distance computation
        Recommended to keep True for fair distance calculation
    
    min_samples_after_removal : int, default=50
        Minimum samples to keep when mode='remove_outliers'
        Safety check to prevent removing too many samples
    
    max_training_samples : int, default=5000
        Maximum training samples to use for distance computation
        For large datasets, randomly sample to improve performance
    
    n_jobs : int, default=1
        Number of parallel jobs for distance computation (-1 = all cores)
    
    backend : str, default='loky'
        Joblib backend for parallelization: 'loky', 'threading', 'multiprocessing'
    
    verbosity : int, default=2
        Logging verbosity
    
    Examples
    --------
    >>> # Mode 1: Add DI as feature for uncertainty quantification
    >>> generator = DissimilarityIndexFeatureGenerator(
    ...     mode='add_feature',
    ...     normalize_features=True
    ... )
    >>> 
    >>> # Mode 2: Flag outliers without removing
    >>> generator = DissimilarityIndexFeatureGenerator(
    ...     mode='flag_outliers',
    ...     di_threshold=1.5,
    ...     distance_metric='manhattan'
    ... )
    >>> 
    >>> # Mode 3: Remove extreme outliers
    >>> generator = DissimilarityIndexFeatureGenerator(
    ...     mode='remove_outliers',
    ...     di_threshold=2.0,
    ...     min_samples_after_removal=100
    ... )
    """
    
    def __init__(
        self,
        mode: Literal['add_feature', 'flag_outliers', 'remove_outliers'] = 'add_feature',
        di_threshold: float = 1.0,
        distance_metric: str = 'euclidean',
        normalize_features: bool = True,
        min_samples_after_removal: int = 50,
        max_training_samples: int = 5000,
        n_jobs: int = 1,
        backend: str = 'loky',
        **kwargs
    ):
        super().__init__(**kwargs)
        
        self.mode = mode
        self.di_threshold = di_threshold
        self.distance_metric = distance_metric
        self.normalize_features = normalize_features
        self.min_samples_after_removal = min_samples_after_removal
        self.max_training_samples = max_training_samples
        self.n_jobs = n_jobs
        self.backend = backend
        
        # Warn about remove_outliers limitation with AutoGluon
        if mode == 'remove_outliers':
            logger.warning(
                "DissimilarityIndexFeatureGenerator: 'remove_outliers' mode has limitations "
                "when used with AutoGluon TabularPredictor.fit() because the feature generator "
                "API does not support filtering labels. Consider using 'add_feature' or "
                "'flag_outliers' modes for AutoGluon integration, or use this mode in standalone "
                "preprocessing."
            )
        
        self._avg_mean_dist: float = 0.0
        self._trained_data: Optional[np.ndarray] = None
        self._scaler: Optional[StandardScaler] = None
        self._numeric_features: list = []
        self._feature_names_in: list = []
    
    def _fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None, **kwargs):
        """
        Fit the dissimilarity index on training data and transform.
        
        Parameters
        ----------
        X : pd.DataFrame
            Input features
        y : pd.Series, optional
            Target variable
        
        Returns
        -------
        tuple
            (X_transformed, type_family_groups_special)
        """
        self._numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        self._feature_names_in = X.columns.tolist()
        
        if len(self._numeric_features) == 0:
            if self.verbosity >= 2:
                logger.warning("DissimilarityIndexFeatureGenerator: No numeric features found")
            return X.copy(), {}
        
        X_numeric = X[self._numeric_features].values
        
        if self.normalize_features:
            self._scaler = StandardScaler()
            X_numeric = self._scaler.fit_transform(X_numeric)
        
        if len(X_numeric) > self.max_training_samples:
            if self.verbosity >= 2:
                logger.info(
                    f"DissimilarityIndexFeatureGenerator: Sampling {self.max_training_samples} "
                    f"from {len(X_numeric)} training samples for efficiency"
                )
            sample_indices = np.random.choice(
                len(X_numeric),
                size=self.max_training_samples,
                replace=False
            )
            X_numeric_sample = X_numeric[sample_indices]
        else:
            X_numeric_sample = X_numeric
        
        with parallel_backend(self.backend, n_jobs=self.n_jobs):
            pairwise = pairwise_distances(X_numeric_sample, metric=self.distance_metric)
        
        np.fill_diagonal(pairwise, np.nan)
        self._avg_mean_dist = np.nanmean(pairwise)
        
        self._trained_data = X_numeric_sample
        
        if self.verbosity >= 2:
            logger.info(
                f"DissimilarityIndexFeatureGenerator: Computed avg_mean_dist = {self._avg_mean_dist:.4f} "
                f"from {len(self._trained_data)} training samples"
            )
        
        return self._apply_di_transform(X, X_numeric, y, is_training=True)
    
    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted dissimilarity index.
        
        Parameters
        ----------
        X : pd.DataFrame
            Input features
        
        Returns
        -------
        pd.DataFrame
            Transformed features
        """
        if len(self._numeric_features) == 0:
            return X.copy()
        
        if self._trained_data is None:
            raise ValueError("DissimilarityIndexFeatureGenerator has not been fitted yet")
        
        X_numeric = X[self._numeric_features].values
        
        if self.normalize_features and self._scaler is not None:
            X_numeric = self._scaler.transform(X_numeric)
        
        return self._apply_di_transform(X, X_numeric, y=None, is_training=False)
    
    def _apply_di_transform(
        self,
        X_original: pd.DataFrame,
        X_numeric: np.ndarray,
        y: Optional[pd.Series],
        is_training: bool
    ):
        """
        Apply DI transformation based on mode.
        
        Parameters
        ----------
        X_original : pd.DataFrame
            Original DataFrame
        X_numeric : np.ndarray
            Normalized numeric features
        y : pd.Series or None
            Target variable (only used in training for remove_outliers mode)
        is_training : bool
            Whether this is fit_transform (True) or transform (False)
        
        Returns
        -------
        tuple or pd.DataFrame
            Depending on is_training
        """
        with parallel_backend(self.backend, n_jobs=self.n_jobs):
            distance = pairwise_distances(
                self._trained_data,
                X_numeric,
                metric=self.distance_metric
            )
        
        di_values = distance.min(axis=0) / self._avg_mean_dist
        
        if self.mode == 'add_feature':
            X_transformed = X_original.copy()
            X_transformed['dissimilarity_index'] = di_values
            
            if self.verbosity >= 3:
                n_high_di = np.sum(di_values >= self.di_threshold)
                logger.info(
                    f"DissimilarityIndexFeatureGenerator: {n_high_di}/{len(di_values)} "
                    f"points have DI >= {self.di_threshold}"
                )
        
        elif self.mode == 'flag_outliers':
            X_transformed = X_original.copy()
            is_inlier = (di_values < self.di_threshold).astype(int)
            X_transformed['is_inlier'] = is_inlier
            
            if self.verbosity >= 2:
                n_outliers = np.sum(is_inlier == 0)
                logger.info(
                    f"DissimilarityIndexFeatureGenerator: Flagged {n_outliers}/{len(di_values)} "
                    f"points as outliers (DI >= {self.di_threshold})"
                )
        
        elif self.mode == 'remove_outliers':
            is_inlier = di_values < self.di_threshold
            n_outliers = np.sum(~is_inlier)
            n_remaining = np.sum(is_inlier)
            
            if n_remaining < self.min_samples_after_removal:
                if self.verbosity >= 1:
                    logger.warning(
                        f"DissimilarityIndexFeatureGenerator: Would remove {n_outliers} outliers, "
                        f"leaving only {n_remaining} samples (< {self.min_samples_after_removal}). "
                        "Keeping all samples instead."
                    )
                X_transformed = X_original.copy()
            else:
                X_transformed = X_original[is_inlier].reset_index(drop=True)
                
                if self.verbosity >= 2:
                    logger.info(
                        f"DissimilarityIndexFeatureGenerator: Removed {n_outliers}/{len(di_values)} "
                        f"outliers with DI >= {self.di_threshold}"
                    )
                
                if is_training and y is not None:
                    y = y[is_inlier].reset_index(drop=True)
        
        else:
            raise ValueError(f"Invalid mode: {self.mode}")
        
        if is_training:
            return X_transformed, {}
        else:
            return X_transformed
    
    @staticmethod
    def get_default_infer_features_in_args() -> dict:
        """Specify that this generator works with numeric features"""
        return dict(valid_raw_types=[R_FLOAT, R_INT])
    
    def get_di_statistics(self) -> dict:
        """
        Get statistics about the fitted dissimilarity index.
        
        Returns
        -------
        dict
            Statistics including avg_mean_dist, training samples count
        """
        return {
            'avg_mean_dist': self._avg_mean_dist,
            'n_training_samples': len(self._trained_data) if self._trained_data is not None else 0,
            'distance_metric': self.distance_metric,
            'di_threshold': self.di_threshold,
            'mode': self.mode
        }
