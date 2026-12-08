import numpy as np
import pandas as pd
from typing import Optional, Literal
import logging
from autogluon.features.generators import AbstractFeatureGenerator
from autogluon.common.features.types import R_FLOAT, R_INT
from sklearn.cluster import DBSCAN as SklearnDBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from joblib import parallel_backend

logger = logging.getLogger(__name__)


class DBSCANFeatureGenerator(AbstractFeatureGenerator):
    """
    DBSCAN-based outlier detection Feature Generator for AutoGluon.
    
    Implements density-based spatial clustering to identify outliers and provide
    cluster membership information. Based on the Datasieve library approach.
    
    DBSCAN (Density-Based Spatial Clustering of Applications with Noise) identifies
    outliers by analyzing local point density. Points in low-density regions are
    classified as outliers (noise), while points in high-density regions form clusters.
    
    Methodology:
    1. Fit: Compute optimal epsilon and min_samples using k-distance elbow detection
    2. Cluster: Run DBSCAN to identify clusters and outliers
    3. Transform: Concatenate new data with training data and re-cluster to classify new points
    
    Point Classification:
    - **Core Point**: Has ≥ min_samples neighbors within epsilon radius
    - **Border Point**: Within epsilon of a core point, but has < min_samples neighbors
    - **Outlier/Noise**: Not reachable from any core point (label = -1)
    
    Three Operating Modes:
    
    1. 'add_feature' (default): Add DBSCAN-based features
       - 'cluster_id': Cluster assignment (-1 for outliers)
       - 'is_outlier': Binary flag (1 = outlier, 0 = inlier)
       - Preserves all data
       - Lets models learn patterns in outliers
       - **Recommended for AutoGluon**
    
    2. 'flag_outliers': Add binary outlier flag only
       - Similar to add_feature with feature_type='is_outlier'
       - Simple categorical feature
       - **Recommended for AutoGluon**
    
    3. 'remove_outliers': Filter out outlier rows
       - Actually removes points labeled as noise by DBSCAN
       - **IMPORTANT**: Has limitations when used with AutoGluon's TabularPredictor.fit()
         because the feature generator API does not support filtering labels.
         Use 'add_feature' or 'flag_outliers' modes for AutoGluon integration,
         or use remove_outliers in standalone preprocessing.
    
    **Recommended Usage with AutoGluon**:
    - Use 'add_feature' or 'flag_outliers' modes with TabularPredictor
    - These modes preserve row counts and work seamlessly with AutoGluon
    - 'remove_outliers' mode is best for standalone preprocessing
    
    **Comparison with DissimilarityIndexFeatureGenerator**:
    - DBSCAN: Density-based, identifies clusters, handles arbitrary shapes
    - DissimilarityIndex: Distance-based, measures deviation from training data
    - Both can be used together for complementary outlier detection
    
    Parameters
    ----------
    mode : str, default='add_feature'
        Operating mode: 'add_feature', 'flag_outliers', or 'remove_outliers'
    
    feature_type : str, default='cluster_id'
        For add_feature mode only: 'cluster_id' or 'is_outlier'
        - 'cluster_id': Add cluster assignment (-1 for outliers)
        - 'is_outlier': Add binary outlier flag
    
    auto_epsilon : bool, default=True
        Automatically compute epsilon using k-distance elbow detection
        If False, must specify epsilon manually
    
    epsilon : float, optional
        Manual epsilon value (radius for neighborhood search)
        Only used if auto_epsilon=False
        Typical range: 0.1 to 2.0 depending on data scale
    
    auto_min_samples : bool, default=True
        Automatically compute min_samples as fraction of training data
        If False, must specify min_samples manually
    
    min_samples : int, optional
        Manual minimum samples for core point
        Only used if auto_min_samples=False
        Typical range: 5 to 100
    
    min_samples_fraction : float, default=0.25
        Fraction of data to use for auto min_samples computation
        Used when auto_min_samples=True
    
    min_samples_bounds : tuple, default=(5, 1000)
        (min, max) bounds for auto-computed min_samples
        Prevents extreme values on very small/large datasets
    
    normalize_features : bool, default=True
        Whether to normalize features before DBSCAN
        Recommended to keep True for fair distance calculation
    
    max_training_samples : int, default=10000
        Maximum training samples for DBSCAN computation
        For efficiency, randomly sample if training data exceeds this
    
    min_samples_after_removal : int, default=50
        Minimum samples to keep when mode='remove_outliers'
        Safety check to prevent removing too many samples
    
    n_jobs : int, default=1
        Number of parallel jobs (-1 = all cores)
    
    backend : str, default='loky'
        Joblib backend for parallelization: 'loky', 'threading', 'multiprocessing'
    
    verbosity : int, default=2
        Logging verbosity
    
    Examples
    --------
    >>> # Mode 1: Add cluster ID as feature
    >>> generator = DBSCANFeatureGenerator(
    ...     mode='add_feature',
    ...     feature_type='cluster_id',
    ...     auto_epsilon=True
    ... )
    >>> 
    >>> # Mode 2: Flag outliers
    >>> generator = DBSCANFeatureGenerator(
    ...     mode='flag_outliers',
    ...     auto_epsilon=True,
    ...     min_samples_fraction=0.2
    ... )
    >>> 
    >>> # Mode 3: Remove outliers (standalone preprocessing)
    >>> generator = DBSCANFeatureGenerator(
    ...     mode='remove_outliers',
    ...     auto_epsilon=False,
    ...     epsilon=0.5,
    ...     min_samples=10
    ... )
    """
    
    def __init__(
        self,
        mode: Literal['add_feature', 'flag_outliers', 'remove_outliers'] = 'add_feature',
        feature_type: Literal['cluster_id', 'is_outlier'] = 'cluster_id',
        auto_epsilon: bool = True,
        epsilon: Optional[float] = None,
        auto_min_samples: bool = True,
        min_samples: Optional[int] = None,
        min_samples_fraction: float = 0.25,
        min_samples_bounds: tuple = (5, 1000),
        normalize_features: bool = True,
        max_training_samples: int = 10000,
        min_samples_after_removal: int = 50,
        n_jobs: int = 1,
        backend: str = 'loky',
        **kwargs
    ):
        super().__init__(**kwargs)
        
        # Validate parameters
        if mode not in ['add_feature', 'flag_outliers', 'remove_outliers']:
            raise ValueError(f"mode must be 'add_feature', 'flag_outliers', or 'remove_outliers', got {mode}")
        
        if feature_type not in ['cluster_id', 'is_outlier']:
            raise ValueError(f"feature_type must be 'cluster_id' or 'is_outlier', got {feature_type}")
        
        if not auto_epsilon and epsilon is None:
            raise ValueError("Must specify epsilon when auto_epsilon=False")
        
        if not auto_min_samples and min_samples is None:
            raise ValueError("Must specify min_samples when auto_min_samples=False")
        
        if not (0.0 < min_samples_fraction < 1.0):
            raise ValueError(f"min_samples_fraction must be between 0 and 1, got {min_samples_fraction}")
        
        self.mode = mode
        self.feature_type = feature_type
        self.auto_epsilon = auto_epsilon
        self.epsilon = epsilon
        self.auto_min_samples = auto_min_samples
        self.min_samples = min_samples
        self.min_samples_fraction = min_samples_fraction
        self.min_samples_bounds = min_samples_bounds
        self.normalize_features = normalize_features
        self.max_training_samples = max_training_samples
        self.min_samples_after_removal = min_samples_after_removal
        self.n_jobs = n_jobs
        self.backend = backend
        
        # Warn about remove_outliers limitation
        if mode == 'remove_outliers':
            logger.warning(
                "DBSCANFeatureGenerator: 'remove_outliers' mode has limitations when used with "
                "AutoGluon TabularPredictor.fit() because the feature generator API does not "
                "support filtering labels. Consider using 'add_feature' or 'flag_outliers' modes "
                "for AutoGluon integration, or use this mode in standalone preprocessing."
            )
        
        # Internal state
        self._dbscan: Optional[SklearnDBSCAN] = None
        self._training_data: Optional[np.ndarray] = None
        self._scaler: Optional[StandardScaler] = None
        self._numeric_features: list = []
        self._feature_names_in: list = []
        self._fitted_epsilon: Optional[float] = None
        self._fitted_min_samples: Optional[int] = None
    
    def _compute_epsilon_and_minpts(self, X: np.ndarray) -> tuple[float, int]:
        """
        Automatically compute optimal epsilon and min_samples using k-distance elbow detection.
        
        Replicates the Datasieve library approach:
        1. Compute min_samples as fraction of data size (with safety bounds)
        2. Find k-nearest neighbors for each point
        3. Compute mean distances to k neighbors
        4. Normalize distances and find elbow using deflection method
        5. Apply rotation-based geometric calculation to identify optimal epsilon
        
        Parameters
        ----------
        X : np.ndarray
            Training data
        
        Returns
        -------
        tuple
            (epsilon, min_samples)
        """
        def normalize_distances(distances):
            """Normalize distances to [0, 1] range"""
            d_min, d_max = distances.min(), distances.max()
            if d_max - d_min < 1e-10:
                return np.zeros_like(distances)
            return (distances - d_min) / (d_max - d_min)
        
        def rotate_point(origin, point, angle):
            """Rotate a point counterclockwise by angle (radians) around origin"""
            x = origin[0] + np.cos(angle) * (point[0] - origin[0]) - \
                np.sin(angle) * (point[1] - origin[1])
            y = origin[1] + np.sin(angle) * (point[0] - origin[0]) + \
                np.cos(angle) * (point[1] - origin[1])
            return (x, y)
        
        # Compute min_samples with safety bounds
        raw_min_samples = int(X.shape[0] * self.min_samples_fraction)
        min_bound, max_bound = self.min_samples_bounds
        MinPts = np.clip(raw_min_samples, min_bound, max_bound)
        
        if self.verbosity >= 3:
            logger.info(
                f"DBSCANFeatureGenerator: Auto min_samples = {MinPts} "
                f"(raw: {raw_min_samples}, bounds: {self.min_samples_bounds})"
            )
        
        # Measure pairwise distances to nearest neighbors
        with parallel_backend(self.backend, n_jobs=self.n_jobs):
            neighbors = NearestNeighbors(n_neighbors=min(MinPts, len(X)))
            neighbors_fit = neighbors.fit(X)
            distances, _ = neighbors_fit.kneighbors(X)
        
        # Compute mean distance to k neighbors for each point
        distances = np.sort(distances, axis=0).mean(axis=1)
        
        # Handle edge case: all distances are zero
        if distances.max() < 1e-10:
            epsilon = 0.1  # Default small epsilon
            if self.verbosity >= 2:
                logger.warning(
                    f"DBSCANFeatureGenerator: All k-distances near zero, using default epsilon={epsilon}"
                )
            return epsilon, MinPts
        
        # Normalize distances for elbow detection
        normalized_distances = normalize_distances(distances)
        x_range = np.linspace(0, 1, len(distances))
        
        # Create diagonal line from first to last point
        line = np.linspace(normalized_distances[0], normalized_distances[-1], len(normalized_distances))
        
        # Find maximum deflection from diagonal
        deflection = np.abs(normalized_distances - line)
        max_deflection_loc = np.where(deflection == deflection.max())[0][0]
        
        # Apply rotation to find elbow point
        origin = (x_range[max_deflection_loc], line[max_deflection_loc])
        point = (x_range[max_deflection_loc], normalized_distances[max_deflection_loc])
        rot_angle = np.pi / 4  # 45 degrees
        elbow_loc = rotate_point(origin, point, rot_angle)
        
        # Convert normalized elbow back to actual distance
        epsilon = elbow_loc[1] * (distances[-1] - distances[0]) + distances[0]
        
        # Apply floor to epsilon (percentile-based heuristic)
        epsilon_floor = np.percentile(distances, 5)
        epsilon = max(epsilon, epsilon_floor)
        
        if self.verbosity >= 2:
            logger.info(
                f"DBSCANFeatureGenerator: Auto epsilon = {epsilon:.4f} "
                f"(elbow: {elbow_loc[1]:.4f}, floor: {epsilon_floor:.4f})"
            )
        
        return epsilon, MinPts
    
    def _fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None, **kwargs):
        """
        Fit DBSCAN on training data and transform.
        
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
        # Select numeric features only
        self._numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        self._feature_names_in = X.columns.tolist()
        
        if len(self._numeric_features) == 0:
            if self.verbosity >= 2:
                logger.warning("DBSCANFeatureGenerator: No numeric features found")
            return X.copy(), {}
        
        X_numeric = X[self._numeric_features].values
        
        # Normalize features if enabled
        if self.normalize_features:
            self._scaler = StandardScaler()
            X_numeric = self._scaler.fit_transform(X_numeric)
        
        # Sample if dataset is too large
        if len(X_numeric) > self.max_training_samples:
            if self.verbosity >= 2:
                logger.info(
                    f"DBSCANFeatureGenerator: Sampling {self.max_training_samples} "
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
        
        # Compute or use manual parameters
        if self.auto_epsilon or self.auto_min_samples:
            eps, min_samp = self._compute_epsilon_and_minpts(X_numeric_sample)
            self._fitted_epsilon = eps if self.auto_epsilon else self.epsilon
            self._fitted_min_samples = min_samp if self.auto_min_samples else self.min_samples
        else:
            self._fitted_epsilon = self.epsilon
            self._fitted_min_samples = self.min_samples
        
        # Fit DBSCAN
        self._dbscan = SklearnDBSCAN(
            eps=self._fitted_epsilon,
            min_samples=self._fitted_min_samples,
            n_jobs=self.n_jobs
        )
        
        with parallel_backend(self.backend, n_jobs=self.n_jobs):
            self._dbscan.fit(X_numeric_sample)
        
        # Store training data for transform
        self._training_data = X_numeric_sample
        
        if self.verbosity >= 2:
            n_clusters = len(set(self._dbscan.labels_)) - (1 if -1 in self._dbscan.labels_ else 0)
            n_outliers = list(self._dbscan.labels_).count(-1)
            logger.info(
                f"DBSCANFeatureGenerator: Found {n_clusters} clusters and {n_outliers} outliers "
                f"with epsilon={self._fitted_epsilon:.4f}, min_samples={self._fitted_min_samples}"
            )
        
        # Apply transformation to full training data (not just sample)
        return self._apply_dbscan_transform(X, X_numeric, y, is_training=True)
    
    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted DBSCAN.
        
        Concatenates new data with training data and re-runs DBSCAN to classify new points.
        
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
        
        if self._training_data is None or self._dbscan is None:
            raise ValueError("DBSCANFeatureGenerator has not been fitted yet")
        
        X_numeric = X[self._numeric_features].values
        
        # Normalize if enabled
        if self.normalize_features and self._scaler is not None:
            X_numeric = self._scaler.transform(X_numeric)
        
        return self._apply_dbscan_transform(X, X_numeric, y=None, is_training=False)
    
    def _apply_dbscan_transform(
        self,
        X_original: pd.DataFrame,
        X_numeric: np.ndarray,
        y: Optional[pd.Series],
        is_training: bool
    ):
        """
        Apply DBSCAN transformation based on mode.
        
        For transform (is_training=False), concatenates new data with training data
        and re-runs DBSCAN to classify new points.
        
        Parameters
        ----------
        X_original : pd.DataFrame
            Original DataFrame
        X_numeric : np.ndarray
            Normalized numeric features
        y : pd.Series or None
            Target variable
        is_training : bool
            Whether this is fit_transform (True) or transform (False)
        
        Returns
        -------
        tuple or pd.DataFrame
            Depending on is_training
        """
        if is_training:
            # For training, use the fitted labels
            labels = self._dbscan.labels_
        else:
            # For inference, concatenate with training data and re-cluster
            num_new = X_numeric.shape[0]
            full_X = np.concatenate([self._training_data, X_numeric], axis=0)
            
            # Re-fit DBSCAN on combined data
            with parallel_backend(self.backend, n_jobs=self.n_jobs):
                temp_dbscan = SklearnDBSCAN(
                    eps=self._fitted_epsilon,
                    min_samples=self._fitted_min_samples,
                    n_jobs=self.n_jobs
                )
                temp_dbscan.fit(full_X)
            
            # Extract labels for new points only
            labels = temp_dbscan.labels_[-num_new:]
            
            if self.verbosity >= 3:
                n_outliers = list(labels).count(-1)
                logger.info(
                    f"DBSCANFeatureGenerator: Classified {n_outliers}/{num_new} "
                    f"new points as outliers"
                )
        
        # Apply mode-specific transformation
        if self.mode == 'add_feature':
            X_transformed = X_original.copy()
            
            if self.feature_type == 'cluster_id':
                X_transformed['dbscan_cluster'] = labels
                if self.verbosity >= 3:
                    n_outliers = list(labels).count(-1)
                    logger.info(
                        f"DBSCANFeatureGenerator: Added cluster_id feature "
                        f"({n_outliers}/{len(labels)} outliers)"
                    )
            
            elif self.feature_type == 'is_outlier':
                X_transformed['dbscan_is_outlier'] = (labels == -1).astype(int)
                if self.verbosity >= 3:
                    n_outliers = (labels == -1).sum()
                    logger.info(
                        f"DBSCANFeatureGenerator: Added is_outlier feature "
                        f"({n_outliers}/{len(labels)} outliers)"
                    )
        
        elif self.mode == 'flag_outliers':
            X_transformed = X_original.copy()
            is_inlier = (labels != -1).astype(int)
            X_transformed['is_inlier'] = is_inlier
            
            if self.verbosity >= 2:
                n_outliers = (labels == -1).sum()
                logger.info(
                    f"DBSCANFeatureGenerator: Flagged {n_outliers}/{len(labels)} "
                    f"points as outliers"
                )
        
        elif self.mode == 'remove_outliers':
            is_inlier = labels != -1
            n_outliers = (~is_inlier).sum()
            n_remaining = is_inlier.sum()
            
            if n_remaining < self.min_samples_after_removal:
                if self.verbosity >= 1:
                    logger.warning(
                        f"DBSCANFeatureGenerator: Would remove {n_outliers} outliers, "
                        f"leaving only {n_remaining} samples (< {self.min_samples_after_removal}). "
                        "Keeping all samples instead."
                    )
                X_transformed = X_original.copy()
            else:
                X_transformed = X_original[is_inlier].reset_index(drop=True)
                
                if self.verbosity >= 2:
                    logger.info(
                        f"DBSCANFeatureGenerator: Removed {n_outliers}/{len(labels)} outliers"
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
    
    def get_dbscan_statistics(self) -> dict:
        """
        Get statistics about the fitted DBSCAN model.
        
        Returns
        -------
        dict
            Statistics including epsilon, min_samples, clusters, outliers
        """
        if self._dbscan is None:
            return {}
        
        n_clusters = len(set(self._dbscan.labels_)) - (1 if -1 in self._dbscan.labels_ else 0)
        n_outliers = list(self._dbscan.labels_).count(-1)
        n_total = len(self._dbscan.labels_)
        
        return {
            'epsilon': self._fitted_epsilon,
            'min_samples': self._fitted_min_samples,
            'n_clusters': n_clusters,
            'n_outliers': n_outliers,
            'n_training_samples': n_total,
            'outlier_ratio': n_outliers / n_total if n_total > 0 else 0,
            'mode': self.mode,
            'feature_type': self.feature_type
        }
