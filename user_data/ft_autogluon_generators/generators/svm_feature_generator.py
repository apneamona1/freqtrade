import logging
import warnings
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDOneClassSVM
from sklearn.preprocessing import StandardScaler
from autogluon.features.generators import AbstractFeatureGenerator

logger = logging.getLogger(__name__)


class SVMFeatureGenerator(AbstractFeatureGenerator):
    """
    AutoGluon Feature Generator using One-Class SVM for outlier detection.
    
    This generator is based on Datasieve's SVMOutlierExtractor, which uses 
    SGDOneClassSVM (Stochastic Gradient Descent One-Class SVM) to detect
    and flag outliers in datasets. It provides three operating modes for
    flexible integration with AutoGluon's TabularPredictor.
    
    Algorithm: One-Class SVM
    -------------------------
    One-Class SVM learns a decision boundary that separates "normal" training
    data from the origin in a transformed feature space. Points are classified
    as inliers or outliers based on their position relative to this boundary:
    
    - **Decision Function**: Returns signed distance to the separating hyperplane
      - Positive values → Inliers (normal points)
      - Negative values → Outliers (anomalies)
    - **Prediction**: Returns +1 for inliers, -1 for outliers
    
    Why SGDOneClassSVM?
    - Linear complexity (scalable to large datasets)
    - Faster training than kernel-based OneClassSVM
    - Lower memory footprint
    - Trade-off: Linear decision boundary only
    
    Operating Modes
    ---------------
    
    1. **add_feature** (Recommended for AutoGluon):
       Adds SVM-based outlier detection features without removing data.
       
       Feature types:
       - 'decision_score': Continuous decision function values
         * Positive = inlier (farther from boundary = more normal)
         * Negative = outlier (closer to boundary = more anomalous)
         * Most informative for ML models
       - 'is_outlier': Binary flag (1 = outlier, 0 = inlier)
         * Simpler categorical feature
         * Based on nu threshold
       
       All training data is preserved, making it ideal for AutoGluon.
       
       Example:
       >>> generator = SVMFeatureGenerator(
       ...     mode='add_feature',
       ...     feature_type='decision_score',
       ...     nu=0.1
       ... )
       >>> predictor = TabularPredictor(label='target').fit(
       ...     train_data=train_df,
       ...     feature_generator=generator
       ... )
    
    2. **flag_outliers** (Recommended for AutoGluon):
       Adds a single binary 'is_inlier' feature (1 = inlier, 0 = outlier).
       Simpler than add_feature mode and compatible with all AutoGluon models.
       
       Example:
       >>> generator = SVMFeatureGenerator(
       ...     mode='flag_outliers',
       ...     nu=0.15
       ... )
    
    3. **remove_outliers** (Standalone Use Only):
       Removes detected outlier rows from the dataset.
       
       ⚠️ LIMITATION: This mode changes the row count, which can cause issues
       with AutoGluon's TabularPredictor.fit() due to label/data misalignment.
       
       Recommended for standalone preprocessing only:
       >>> generator = SVMFeatureGenerator(
       ...     mode='remove_outliers',
       ...     nu=0.1
       ... )
       >>> X_clean, y_clean = generator.fit_transform(X_train, y_train)
       >>> # Then train separately
       >>> predictor = TabularPredictor(label='target').fit(
       ...     train_data=pd.concat([X_clean, y_clean], axis=1)
       ... )
    
    Parameters
    ----------
    mode : str, default='add_feature'
        Operating mode: 'add_feature', 'flag_outliers', or 'remove_outliers'
    
    feature_type : str, default='decision_score'
        For add_feature mode:
        - 'decision_score': Add continuous decision function values
        - 'is_outlier': Add binary outlier flags
    
    nu : float, default=0.1
        Upper bound on the fraction of training errors and lower bound on
        the fraction of support vectors. Should be in (0, 1]. Controls the
        trade-off between maximizing the distance from the origin and the
        number of outliers detected.
        - Higher nu → more outliers flagged
        - Lower nu → stricter (fewer outliers)
        Typically set to the expected proportion of outliers (e.g., 0.1 = 10%)
    
    max_iter : int, default=1000
        Maximum number of iterations for SGD training
    
    tol : float, default=1e-3
        Tolerance for stopping criterion
    
    learning_rate : str, default='optimal'
        Learning rate schedule:
        - 'constant': eta = eta0
        - 'optimal': eta = 1.0 / (alpha * (t + t0))
        - 'invscaling': eta = eta0 / pow(t, power_t)
        - 'adaptive': eta = eta0, as long as training keeps decreasing
    
    fit_intercept : bool, default=True
        Whether to estimate the intercept in the decision function
    
    normalize_features : bool, default=True
        Whether to apply StandardScaler before SVM. Highly recommended as
        SVM is sensitive to feature scales. When True, fits a StandardScaler
        during training and applies it during transformation.
    
    max_training_samples : int, default=10000
        Maximum number of samples to use for SVM training. If the training
        data exceeds this size, a random sample is used. This helps with
        computational efficiency on large datasets.
    
    random_state : int, default=42
        Random seed for reproducibility in both SVM training and sampling
    
    n_jobs : int, default=-1
        Number of parallel jobs for any parallelizable operations.
        -1 means using all processors
    
    backend : str, default='loky'
        Joblib backend for parallelization: 'loky', 'threading', or 'multiprocessing'
    
    Attributes
    ----------
    svm_ : SGDOneClassSVM
        Fitted One-Class SVM model
    
    scaler_ : StandardScaler or None
        Fitted StandardScaler if normalize_features=True, else None
    
    numeric_features_ : list
        List of numeric feature names used for SVM
    
    outlier_count_train_ : int
        Number of outliers detected in training data
    
    Examples
    --------
    Add continuous decision scores:
    >>> from src.svm_feature_generator import SVMFeatureGenerator
    >>> generator = SVMFeatureGenerator(
    ...     mode='add_feature',
    ...     feature_type='decision_score',
    ...     nu=0.1
    ... )
    >>> X_transformed, _ = generator.fit_transform(X_train, y_train)
    
    Flag outliers with binary feature:
    >>> generator = SVMFeatureGenerator(
    ...     mode='flag_outliers',
    ...     nu=0.15
    ... )
    >>> predictor = TabularPredictor(label='target').fit(
    ...     train_data=train_df,
    ...     feature_generator=generator
    ... )
    
    Ensemble with other outlier detectors:
    >>> from autogluon.features.generators import PipelineFeatureGenerator
    >>> from src.svm_feature_generator import SVMFeatureGenerator
    >>> from src.dbscan_feature_generator import DBSCANFeatureGenerator
    >>> from src.dissimilarity_index_generator import DissimilarityIndexFeatureGenerator
    >>> 
    >>> pipeline = PipelineFeatureGenerator(
    ...     generators=[
    ...         [
    ...             SVMFeatureGenerator(mode='add_feature'),
    ...             DBSCANFeatureGenerator(mode='add_feature'),
    ...             DissimilarityIndexFeatureGenerator(mode='add_feature')
    ...         ]
    ...     ]
    ... )
    
    Comparison: SVM vs DBSCAN vs DissimilarityIndex
    ------------------------------------------------
    
    | Aspect              | SVM                  | DBSCAN              | DI                   |
    |---------------------|----------------------|---------------------|----------------------|
    | Method              | Hyperplane           | Density clustering  | Distance threshold   |
    | Outlier Definition  | Far from boundary    | Low density         | Far from training    |
    | Decision Boundary   | Linear hyperplane    | Arbitrary shapes    | Distance-based       |
    | Continuous Scores   | Yes (decision_func)  | No                  | Yes (DI values)      |
    | Best For            | Well-separated data  | Multi-modal         | Uniform distributions|
    | Scalability         | Good (SGD)           | Moderate            | Good                 |
    
    When to Use SVM:
    - Well-defined "normal" data that forms distinct patterns
    - Need continuous anomaly scores for model training
    - Linear separability of normal vs outlier regions
    - Moderate to large datasets (SGD scales well)
    
    When to Use DBSCAN:
    - Multi-modal data with multiple "normal" regions
    - Non-spherical cluster shapes
    - Need cluster membership information
    
    When to Use DissimilarityIndex:
    - Simple, uniform data distributions
    - Fast computation required
    - Measure deviation from training distribution
    
    **Best Practice**: Use all three together for ensemble outlier detection!
    
    Notes
    -----
    - Only numeric features are used for SVM computation
    - Categorical features are passed through unchanged
    - Feature scaling is highly recommended (normalize_features=True)
    - The nu parameter is the most important tuning parameter
    - For remove_outliers mode, use standalone preprocessing only
    
    References
    ----------
    - Datasieve library: https://github.com/emergentmethods/datasieve
    - SGDOneClassSVM: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDOneClassSVM.html
    - One-Class SVM: https://scikit-learn.org/stable/modules/outlier_detection.html
    """
    
    def __init__(
        self,
        mode: str = 'add_feature',
        feature_type: str = 'decision_score',
        nu: float = 0.1,
        max_iter: int = 1000,
        tol: float = 1e-3,
        learning_rate: str = 'optimal',
        fit_intercept: bool = True,
        normalize_features: bool = True,
        max_training_samples: int = 10000,
        random_state: int = 42,
        n_jobs: int = -1,
        backend: str = 'loky',
        **kwargs
    ):
        super().__init__(**kwargs)
        
        # Validate mode
        valid_modes = ['add_feature', 'flag_outliers', 'remove_outliers']
        if mode not in valid_modes:
            raise ValueError(
                f"mode must be one of {valid_modes}, got '{mode}'"
            )
        
        # Validate feature_type
        valid_feature_types = ['decision_score', 'is_outlier']
        if feature_type not in valid_feature_types:
            raise ValueError(
                f"feature_type must be one of {valid_feature_types}, got '{feature_type}'"
            )
        
        # Validate nu
        if not 0 < nu <= 1:
            raise ValueError(
                f"nu must be in (0, 1], got {nu}"
            )
        
        self.mode = mode
        self.feature_type = feature_type
        self.nu = nu
        self.max_iter = max_iter
        self.tol = tol
        self.learning_rate = learning_rate
        self.fit_intercept = fit_intercept
        self.normalize_features = normalize_features
        self.max_training_samples = max_training_samples
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.backend = backend
        
        # Emit warning for remove_outliers mode
        if self.mode == 'remove_outliers':
            warnings.warn(
                "⚠️ remove_outliers mode changes row counts, which can cause issues "
                "with AutoGluon's TabularPredictor.fit() due to label/data misalignment. "
                "This mode is recommended for standalone preprocessing only. "
                "Consider using 'add_feature' or 'flag_outliers' modes for AutoGluon integration.",
                UserWarning,
                stacklevel=2
            )
        
        # Initialize SVM
        self.svm_ = SGDOneClassSVM(
            nu=self.nu,
            max_iter=self.max_iter,
            tol=self.tol,
            learning_rate=self.learning_rate,
            fit_intercept=self.fit_intercept,
            random_state=self.random_state
        )
        
        # Initialize scaler (will be fitted during _fit_transform)
        self.scaler_ = None
        
        # Store feature information
        self.numeric_features_ = None
        self.outlier_count_train_ = 0
    
    def _fit_transform(self, X: pd.DataFrame, y: pd.Series = None, **kwargs) -> Tuple[pd.DataFrame, dict]:
        """
        Fit the SVM to training data and transform it.
        
        Parameters
        ----------
        X : pd.DataFrame
            Training features
        y : pd.Series, optional
            Training labels (unused but kept for API consistency)
        
        Returns
        -------
        X_transformed : pd.DataFrame
            Transformed features based on mode
        type_family_groups_special : dict
            Empty dict (let AutoGluon infer types)
        """
        # Select only numeric features
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if not numeric_features:
            logger.warning("No numeric features found for SVM. Returning original data.")
            return X, {}
        
        self.numeric_features_ = numeric_features
        X_numeric = X[numeric_features].copy()
        
        # Sample if dataset is too large
        if len(X_numeric) > self.max_training_samples:
            logger.info(
                f"Sampling {self.max_training_samples} from {len(X_numeric)} training samples for SVM"
            )
            np.random.seed(self.random_state)
            sample_indices = np.random.choice(
                len(X_numeric), 
                self.max_training_samples, 
                replace=False
            )
            X_numeric_sample = X_numeric.iloc[sample_indices]
        else:
            X_numeric_sample = X_numeric
        
        # Normalize features if requested
        if self.normalize_features:
            self.scaler_ = StandardScaler()
            X_numeric_normalized = self.scaler_.fit_transform(X_numeric_sample)
        else:
            X_numeric_normalized = X_numeric_sample.values
        
        # Fit SVM
        logger.info(f"Fitting SGDOneClassSVM with nu={self.nu}")
        self.svm_.fit(X_numeric_normalized)
        
        # Transform the full training data
        return self._transform(X, y, **kwargs)
    
    def _transform(self, X: pd.DataFrame, y: pd.Series = None, **kwargs) -> Tuple[pd.DataFrame, dict]:
        """
        Transform data using the fitted SVM.
        
        Parameters
        ----------
        X : pd.DataFrame
            Features to transform
        y : pd.Series, optional
            Labels (unused but kept for API consistency)
        
        Returns
        -------
        X_transformed : pd.DataFrame
            Transformed features based on mode
        type_family_groups_special : dict
            Empty dict (let AutoGluon infer types)
        """
        if self.numeric_features_ is None:
            raise ValueError("Generator has not been fitted yet. Call fit_transform first.")
        
        X_numeric = X[self.numeric_features_].copy()
        
        # Normalize if scaler was fitted
        if self.scaler_ is not None:
            X_numeric_normalized = self.scaler_.transform(X_numeric)
        else:
            X_numeric_normalized = X_numeric.values
        
        # Get predictions and decision scores
        predictions = self.svm_.predict(X_numeric_normalized)  # +1 or -1
        decision_scores = self.svm_.decision_function(X_numeric_normalized)  # continuous
        
        # Convert predictions: +1 (inlier) → 0, -1 (outlier) → 1 for is_outlier flag
        is_outlier = np.where(predictions == -1, 1, 0)
        
        # Count outliers for logging
        outlier_count = np.sum(is_outlier)
        if y is None:
            logger.info(f"SVM detected {outlier_count} outliers out of {len(X)} samples")
        else:
            self.outlier_count_train_ = outlier_count
            logger.info(
                f"SVM detected {outlier_count} outliers out of {len(X)} training samples "
                f"({100 * outlier_count / len(X):.2f}%)"
            )
        
        # Apply mode-specific transformations
        if self.mode == 'add_feature':
            X_transformed = X.copy()
            
            if self.feature_type == 'decision_score':
                # Add continuous decision scores
                X_transformed['svm_decision_score'] = decision_scores
                logger.info("Added 'svm_decision_score' feature (continuous)")
            
            elif self.feature_type == 'is_outlier':
                # Add binary outlier flag
                X_transformed['svm_is_outlier'] = is_outlier
                logger.info("Added 'svm_is_outlier' feature (binary)")
        
        elif self.mode == 'flag_outliers':
            # Add is_inlier flag (inverse of is_outlier)
            X_transformed = X.copy()
            X_transformed['is_inlier'] = 1 - is_outlier
            logger.info("Added 'is_inlier' feature (binary)")
        
        elif self.mode == 'remove_outliers':
            # Filter out outliers
            inlier_mask = (is_outlier == 0)
            X_transformed = X[inlier_mask].copy()
            
            removed_count = len(X) - len(X_transformed)
            logger.info(
                f"Removed {removed_count} outliers, kept {len(X_transformed)} inliers"
            )
        
        # Return with empty type_family_groups_special (let AutoGluon infer)
        return X_transformed, {}
    
    @staticmethod
    def get_default_infer_features_in_args() -> dict:
        """Required by AutoGluon."""
        return {}
