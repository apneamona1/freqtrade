from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from autogluon.features.generators import AbstractFeatureGenerator

from .svm_feature_generator import SVMFeatureGenerator
from .dbscan_feature_generator import DBSCANFeatureGenerator
from .dissimilarity_index_generator import DissimilarityIndexFeatureGenerator


class EnsembleOutlierGenerator(AbstractFeatureGenerator):
    """
    Ensemble outlier detector combining multiple outlier detection methods with voting.
    
    This generator combines SVM, DBSCAN, and DissimilarityIndex outlier detectors
    and uses voting mechanisms to make robust outlier predictions on unseen data.
    
    Voting Strategies
    -----------------
    - 'majority': Mark as outlier if ≥50% of detectors agree (e.g., 2 out of 3)
    - 'unanimous': Mark as outlier only if ALL detectors agree
    - 'any': Mark as outlier if ANY detector flags it (union)
    - 'threshold': Mark as outlier if ≥threshold detectors agree
    - 'weighted': Use weighted voting with detector-specific weights
    
    Generated Features
    ------------------
    - ensemble_is_outlier: Binary flag based on voting strategy
    - ensemble_outlier_count: Number of detectors that flagged as outlier
    - ensemble_outlier_score: Proportion of detectors that flagged (0.0 to 1.0)
    - svm_is_outlier: Individual SVM prediction (if SVM enabled)
    - dbscan_is_outlier: Individual DBSCAN prediction (if DBSCAN enabled)
    - di_is_outlier: Individual DI prediction (if DI enabled)
    
    Parameters
    ----------
    use_svm : bool, default=True
        Whether to include SVM outlier detector
    use_dbscan : bool, default=True
        Whether to include DBSCAN outlier detector
    use_di : bool, default=True
        Whether to include DissimilarityIndex outlier detector
    voting_strategy : str, default='majority'
        Voting strategy: 'majority', 'unanimous', 'any', 'threshold', 'weighted'
    voting_threshold : int, optional
        For 'threshold' strategy: minimum number of detectors that must agree
    voting_weights : Dict[str, float], optional
        For 'weighted' strategy: weights for each detector
        Example: {'svm': 0.4, 'dbscan': 0.3, 'di': 0.3}
    weighted_threshold : float, default=0.5
        For 'weighted' strategy: threshold for weighted score
    svm_params : dict, optional
        Parameters for SVMFeatureGenerator (e.g., {'nu': 0.1, 'max_iter': 1000})
    dbscan_params : dict, optional
        Parameters for DBSCANFeatureGenerator (e.g., {'min_samples': 5})
    di_params : dict, optional
        Parameters for DissimilarityIndexFeatureGenerator
    include_individual_flags : bool, default=True
        Whether to include individual detector flags in output
    
    Examples
    --------
    >>> from autogluontabular.pipeline import EnsembleOutlierGenerator
    >>> from autogluon.tabular import TabularPredictor
    >>> 
    >>> # Majority voting (2 out of 3 must agree)
    >>> ensemble = EnsembleOutlierGenerator(
    ...     voting_strategy='majority',
    ...     use_svm=True,
    ...     use_dbscan=True,
    ...     use_di=True
    ... )
    >>> predictor = TabularPredictor(label='target').fit(
    ...     train_data=train_df,
    ...     feature_generator=ensemble
    ... )
    >>> 
    >>> # Unanimous voting (all must agree - strict)
    >>> strict_ensemble = EnsembleOutlierGenerator(
    ...     voting_strategy='unanimous'
    ... )
    >>> 
    >>> # Threshold voting (at least 2 must agree)
    >>> threshold_ensemble = EnsembleOutlierGenerator(
    ...     voting_strategy='threshold',
    ...     voting_threshold=2
    ... )
    >>> 
    >>> # Weighted voting (SVM has more influence)
    >>> weighted_ensemble = EnsembleOutlierGenerator(
    ...     voting_strategy='weighted',
    ...     voting_weights={'svm': 0.5, 'dbscan': 0.25, 'di': 0.25},
    ...     weighted_threshold=0.5
    ... )
    >>> 
    >>> # Custom detector configuration
    >>> custom_ensemble = EnsembleOutlierGenerator(
    ...     voting_strategy='majority',
    ...     svm_params={'nu': 0.15, 'max_iter': 2000},
    ...     dbscan_params={'min_samples': 10},
    ...     di_params={'k': 10}
    ... )
    
    Notes
    -----
    - At least one detector must be enabled (use_svm, use_dbscan, or use_di)
    - Voting strategies provide different trade-offs:
      * 'majority': Balanced approach, reduces false positives
      * 'unanimous': Very strict, minimizes false positives
      * 'any': Very sensitive, catches all potential outliers
      * 'threshold': Flexible control over agreement level
      * 'weighted': Prioritize more reliable detectors
    - Each detector learns on training data and applies to unseen test data
    - Ensemble approach is more robust than single detector
    """
    
    def __init__(
        self,
        use_svm: bool = True,
        use_dbscan: bool = True,
        use_di: bool = True,
        voting_strategy: str = 'majority',
        voting_threshold: Optional[int] = None,
        voting_weights: Optional[Dict[str, float]] = None,
        weighted_threshold: float = 0.5,
        svm_params: Optional[Dict] = None,
        dbscan_params: Optional[Dict] = None,
        di_params: Optional[Dict] = None,
        include_individual_flags: bool = True,
        **kwargs
    ):
        super().__init__(**kwargs)
        
        # Validate at least one detector is enabled
        if not any([use_svm, use_dbscan, use_di]):
            raise ValueError("At least one detector must be enabled (use_svm, use_dbscan, or use_di)")
        
        # Validate voting strategy
        valid_strategies = ['majority', 'unanimous', 'any', 'threshold', 'weighted']
        if voting_strategy not in valid_strategies:
            raise ValueError(f"voting_strategy must be one of {valid_strategies}, got '{voting_strategy}'")
        
        # Validate threshold strategy
        if voting_strategy == 'threshold':
            if voting_threshold is None:
                raise ValueError("voting_threshold must be specified for 'threshold' strategy")
            num_detectors = sum([use_svm, use_dbscan, use_di])
            if voting_threshold < 1 or voting_threshold > num_detectors:
                raise ValueError(f"voting_threshold must be between 1 and {num_detectors}")
        
        # Validate weighted strategy
        if voting_strategy == 'weighted':
            if voting_weights is None:
                voting_weights = {}
                if use_svm:
                    voting_weights['svm'] = 1.0 / sum([use_svm, use_dbscan, use_di])
                if use_dbscan:
                    voting_weights['dbscan'] = 1.0 / sum([use_svm, use_dbscan, use_di])
                if use_di:
                    voting_weights['di'] = 1.0 / sum([use_svm, use_dbscan, use_di])
            else:
                enabled_keys = []
                if use_svm:
                    enabled_keys.append('svm')
                if use_dbscan:
                    enabled_keys.append('dbscan')
                if use_di:
                    enabled_keys.append('di')
                
                for key in enabled_keys:
                    if key not in voting_weights:
                        raise ValueError(f"voting_weights must include '{key}' since use_{key}=True")
        
        self.use_svm = use_svm
        self.use_dbscan = use_dbscan
        self.use_di = use_di
        self.voting_strategy = voting_strategy
        self.voting_threshold = voting_threshold
        self.voting_weights = voting_weights or {}
        self.weighted_threshold = weighted_threshold
        self.include_individual_flags = include_individual_flags
        
        # Initialize detectors
        self._detectors = {}
        
        if use_svm:
            svm_params = svm_params or {}
            self._detectors['svm'] = SVMFeatureGenerator(
                mode='add_feature',
                feature_type='is_outlier',
                **svm_params
            )
        
        if use_dbscan:
            dbscan_params = dbscan_params or {}
            self._detectors['dbscan'] = DBSCANFeatureGenerator(
                mode='add_feature',
                feature_type='is_outlier',
                **dbscan_params
            )
        
        if use_di:
            di_params = di_params or {}
            # DI generator uses flag_outliers mode to get binary is_inlier column
            self._detectors['di'] = DissimilarityIndexFeatureGenerator(
                mode='flag_outliers',
                **di_params
            )
    
    def _fit_transform(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None, **kwargs
    ) -> Tuple[pd.DataFrame, dict]:
        """
        Fit all detectors on training data and generate ensemble outlier features.
        
        Parameters
        ----------
        X : pd.DataFrame
            Training data
        y : pd.Series, optional
            Target variable (not used for outlier detection)
        
        Returns
        -------
        X_transformed : pd.DataFrame
            Original data with ensemble outlier features added
        type_family_groups_special : dict
            AutoGluon feature type metadata
        """
        X_out = X.copy()
        
        # Store individual detector predictions
        detector_predictions = {}
        
        # Fit and transform each detector
        for name, detector in self._detectors.items():
            X_detector, _ = detector._fit_transform(X, y, **kwargs)
            
            # Extract outlier predictions (handle case where detector returns no features)
            if name == 'svm':
                outlier_col = 'svm_is_outlier'
                if outlier_col in X_detector.columns:
                    detector_predictions[name] = X_detector[outlier_col].values
                else:
                    # SVM found no numeric features, mark all as inliers
                    detector_predictions[name] = np.zeros(len(X), dtype=int)
            elif name == 'dbscan':
                outlier_col = 'dbscan_is_outlier'
                if outlier_col in X_detector.columns:
                    detector_predictions[name] = X_detector[outlier_col].values
                else:
                    # DBSCAN found no numeric features, mark all as inliers
                    detector_predictions[name] = np.zeros(len(X), dtype=int)
            elif name == 'di':
                # DI creates is_inlier, need to invert to is_outlier
                if 'is_inlier' in X_detector.columns:
                    detector_predictions[name] = 1 - X_detector['is_inlier'].values
                else:
                    # DI found no numeric features, mark all as inliers
                    detector_predictions[name] = np.zeros(len(X), dtype=int)
                outlier_col = 'di_is_outlier'
            
            # Add individual flags if requested
            if self.include_individual_flags:
                X_out[outlier_col] = detector_predictions[name]
        
        # Apply voting strategy
        ensemble_outlier = self._apply_voting(detector_predictions)
        
        # Add ensemble features
        X_out['ensemble_is_outlier'] = ensemble_outlier
        
        # Add outlier count and score
        outlier_matrix = np.column_stack(list(detector_predictions.values()))
        X_out['ensemble_outlier_count'] = outlier_matrix.sum(axis=1)
        X_out['ensemble_outlier_score'] = outlier_matrix.mean(axis=1)
        
        # Define feature types for AutoGluon
        type_family_groups_special = {
            'binned': []
        }
        
        return X_out, type_family_groups_special
    
    def _transform(self, X: pd.DataFrame, **kwargs) -> Tuple[pd.DataFrame, dict]:
        """
        Apply fitted detectors to new unseen data and generate ensemble predictions.
        
        Parameters
        ----------
        X : pd.DataFrame
            New unseen data
        
        Returns
        -------
        X_transformed : pd.DataFrame
            Original data with ensemble outlier features added
        type_family_groups_special : dict
            AutoGluon feature type metadata
        """
        X_out = X.copy()
        
        # Store individual detector predictions
        detector_predictions = {}
        
        # Transform each detector
        for name, detector in self._detectors.items():
            # DI and DBSCAN _transform returns DataFrame, SVM returns tuple
            if name in ['di', 'dbscan']:
                X_detector = detector._transform(X, **kwargs)
            else:
                X_detector, _ = detector._transform(X, **kwargs)
            
            # Extract outlier predictions (handle case where detector returns no features)
            if name == 'svm':
                outlier_col = 'svm_is_outlier'
                if outlier_col in X_detector.columns:
                    detector_predictions[name] = X_detector[outlier_col].values
                else:
                    # SVM found no numeric features, mark all as inliers
                    detector_predictions[name] = np.zeros(len(X), dtype=int)
            elif name == 'dbscan':
                outlier_col = 'dbscan_is_outlier'
                if outlier_col in X_detector.columns:
                    detector_predictions[name] = X_detector[outlier_col].values
                else:
                    # DBSCAN found no numeric features, mark all as inliers
                    detector_predictions[name] = np.zeros(len(X), dtype=int)
            elif name == 'di':
                # DI creates is_inlier, need to invert to is_outlier
                if 'is_inlier' in X_detector.columns:
                    detector_predictions[name] = 1 - X_detector['is_inlier'].values
                else:
                    # DI found no numeric features, mark all as inliers
                    detector_predictions[name] = np.zeros(len(X), dtype=int)
                outlier_col = 'di_is_outlier'
            
            # Add individual flags if requested
            if self.include_individual_flags:
                X_out[outlier_col] = detector_predictions[name]
        
        # Apply voting strategy
        ensemble_outlier = self._apply_voting(detector_predictions)
        
        # Add ensemble features
        X_out['ensemble_is_outlier'] = ensemble_outlier
        
        # Add outlier count and score
        outlier_matrix = np.column_stack(list(detector_predictions.values()))
        X_out['ensemble_outlier_count'] = outlier_matrix.sum(axis=1)
        X_out['ensemble_outlier_score'] = outlier_matrix.mean(axis=1)
        
        # Define feature types for AutoGluon
        type_family_groups_special = {
            'binned': []
        }
        
        return X_out, type_family_groups_special
    
    def _apply_voting(self, detector_predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Apply voting strategy to combine detector predictions.
        
        Parameters
        ----------
        detector_predictions : Dict[str, np.ndarray]
            Dictionary mapping detector name to binary predictions
        
        Returns
        -------
        ensemble_outlier : np.ndarray
            Binary ensemble outlier predictions
        """
        # Stack predictions into matrix
        outlier_matrix = np.column_stack(list(detector_predictions.values()))
        num_detectors = outlier_matrix.shape[1]
        
        if self.voting_strategy == 'majority':
            # Outlier if ≥50% agree
            outlier_count = outlier_matrix.sum(axis=1)
            ensemble_outlier = (outlier_count >= (num_detectors / 2.0)).astype(int)
        
        elif self.voting_strategy == 'unanimous':
            # Outlier only if ALL agree
            ensemble_outlier = (outlier_matrix.sum(axis=1) == num_detectors).astype(int)
        
        elif self.voting_strategy == 'any':
            # Outlier if ANY detector flags it
            ensemble_outlier = (outlier_matrix.sum(axis=1) > 0).astype(int)
        
        elif self.voting_strategy == 'threshold':
            # Outlier if ≥threshold detectors agree
            outlier_count = outlier_matrix.sum(axis=1)
            ensemble_outlier = (outlier_count >= self.voting_threshold).astype(int)
        
        elif self.voting_strategy == 'weighted':
            # Weighted voting
            detector_names = list(detector_predictions.keys())
            weighted_score = np.zeros(outlier_matrix.shape[0])
            
            for i, name in enumerate(detector_names):
                weight = self.voting_weights.get(name, 0.0)
                weighted_score += weight * outlier_matrix[:, i]
            
            ensemble_outlier = (weighted_score >= self.weighted_threshold).astype(int)
        
        return ensemble_outlier
    
    @staticmethod
    def get_default_infer_features_in_args() -> dict:
        return dict(
            required_raw_special_pairs=[
            ]
        )
