"""
MultilabelPredictor: Manage multiple TabularPredictor instances for multi-label prediction.

This module provides a wrapper that manages multiple AutoGluon TabularPredictor objects,
one for each target label, enabling multi-label/multi-target regression or classification.
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import tempfile
import shutil

from autogluon.tabular import TabularPredictor

logger = logging.getLogger(__name__)


class MultilabelPredictor:
    """
    Multi-label predictor managing multiple TabularPredictor instances.
    
    This class enables multi-label/multi-target learning by training separate
    TabularPredictor models for each target variable. It provides an interface
    similar to TabularPredictor but operates on multiple labels simultaneously.
    
    Use Cases:
    - Multi-target regression: Predict multiple price targets (short-term, mid-term, long-term)
    - Multi-label classification: Predict multiple market conditions (trend, volatility, momentum)
    - Mixed targets: Different prediction tasks for same input features
    
    Parameters
    ----------
    labels : List[str]
        List of target column names to predict
    problem_types : Union[str, Dict[str, str]]
        Problem type for each label. Can be:
        - str: Same problem type for all labels ('regression' or 'classification')
        - Dict[str, str]: Problem type per label {'label1': 'regression', 'label2': 'classification'}
    eval_metrics : Optional[Union[str, Dict[str, str]]]
        Evaluation metric for each label. Can be:
        - str: Same metric for all labels
        - Dict[str, str]: Metric per label
        - None: Use default metrics
    verbosity : int
        Verbosity level (0-4)
    path : Optional[str]
        Base path to save models. Each label gets a subdirectory.
    
    Examples
    --------
    >>> # Multi-target regression
    >>> mlp = MultilabelPredictor(
    ...     labels=['target_1h', 'target_4h', 'target_24h'],
    ...     problem_types='regression',
    ...     eval_metrics='root_mean_squared_error'
    ... )
    >>> mlp.fit(train_data, time_limit=300, presets='best_quality')
    >>> predictions = mlp.predict(test_data)
    
    >>> # Mixed problem types
    >>> mlp = MultilabelPredictor(
    ...     labels=['price_change', 'direction'],
    ...     problem_types={'price_change': 'regression', 'direction': 'classification'},
    ...     eval_metrics={'price_change': 'root_mean_squared_error', 'direction': 'accuracy'}
    ... )
    """
    
    def __init__(
        self,
        labels: List[str],
        problem_types: Union[str, Dict[str, str]] = 'regression',
        eval_metrics: Optional[Union[str, Dict[str, str]]] = None,
        verbosity: int = 2,
        path: Optional[str] = None
    ):
        """Initialize MultilabelPredictor."""
        if not labels:
            raise ValueError("Must provide at least one label")
        
        self.labels = labels
        self.verbosity = verbosity
        self.base_path = Path(path) if path else None
        
        # Convert problem_types to dict
        if isinstance(problem_types, str):
            self.problem_types = {label: problem_types for label in labels}
        else:
            self.problem_types = problem_types
        
        # Validate all labels have problem types
        for label in labels:
            if label not in self.problem_types:
                raise ValueError(f"Missing problem_type for label: {label}")
        
        # Convert eval_metrics to dict
        if eval_metrics is None:
            self.eval_metrics = {
                label: self._get_default_metric(self.problem_types[label])
                for label in labels
            }
        elif isinstance(eval_metrics, str):
            self.eval_metrics = {label: eval_metrics for label in labels}
        else:
            self.eval_metrics = eval_metrics
        
        # Dictionary to store predictors for each label
        self.predictors: Dict[str, TabularPredictor] = {}
        
        logger.info(
            f"MultilabelPredictor initialized with {len(labels)} labels: {labels}"
        )
    
    @staticmethod
    def _get_default_metric(problem_type: str) -> str:
        """Get default metric for problem type."""
        if problem_type == 'regression':
            return 'root_mean_squared_error'
        elif problem_type in ['binary', 'multiclass']:
            return 'accuracy'
        else:
            return 'auto'
    
    def fit(
        self,
        train_data: pd.DataFrame,
        time_limit: Optional[int] = None,
        presets: Optional[str] = None,
        hyperparameters: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> 'MultilabelPredictor':
        """
        Train a separate TabularPredictor for each label.
        
        Parameters
        ----------
        train_data : pd.DataFrame
            Training data with all features and all target labels
        time_limit : Optional[int]
            Time limit in seconds per label (total time = time_limit * num_labels)
        presets : Optional[str]
            Quality preset for each predictor
        hyperparameters : Optional[Dict[str, Any]]
            Hyperparameters to use for each predictor
        **kwargs
            Additional arguments passed to each TabularPredictor.fit()
        
        Returns
        -------
        self
            Fitted MultilabelPredictor
        """
        # Validate all labels exist in train_data
        missing_labels = set(self.labels) - set(train_data.columns)
        if missing_labels:
            raise ValueError(f"Labels not found in train_data: {missing_labels}")
        
        # Get feature columns (all columns except labels)
        feature_cols = [col for col in train_data.columns if col not in self.labels]
        
        logger.info(f"Training {len(self.labels)} models with {len(feature_cols)} features")
        
        # Train a predictor for each label
        for label in self.labels:
            logger.info(f"Training model for label: {label}")
            
            # Create label-specific training data (features + only this label)
            # This prevents data leakage from other target columns
            label_train_data = train_data[feature_cols + [label]].copy()
            
            logger.info(
                f"  Label-specific data shape: {label_train_data.shape} "
                f"(features: {len(feature_cols)}, label: {label})"
            )
            
            # Create label-specific directory
            if self.base_path:
                label_path = self.base_path / f"predictor_{label}"
                label_path.mkdir(parents=True, exist_ok=True)
                predictor_path = str(label_path)
            else:
                predictor_path = tempfile.mkdtemp(prefix=f"autogluon_{label}_")
            
            # Initialize predictor for this label
            predictor = TabularPredictor(
                label=label,
                problem_type=self.problem_types[label],
                eval_metric=self.eval_metrics[label],
                verbosity=self.verbosity,
                path=predictor_path
            )
            
            # Fit the predictor on label-specific data
            fit_params = kwargs.copy()
            if time_limit is not None:
                fit_params['time_limit'] = time_limit
            if presets is not None:
                fit_params['presets'] = presets
            if hyperparameters is not None:
                fit_params['hyperparameters'] = hyperparameters
            
            predictor.fit(train_data=label_train_data, **fit_params)
            
            # Store predictor
            self.predictors[label] = predictor
            
            # Log results
            best_model = predictor.model_best
            logger.info(f"Best model for {label}: {best_model}")
        
        logger.info("All models trained successfully")
        return self
    
    def predict(
        self,
        data: pd.DataFrame,
        as_pandas: bool = True
    ) -> Union[pd.DataFrame, Dict[str, np.ndarray]]:
        """
        Predict all labels for given data.
        
        Parameters
        ----------
        data : pd.DataFrame
            Features to predict on
        as_pandas : bool
            If True, return DataFrame with columns for each label.
            If False, return dict of {label: predictions_array}
        
        Returns
        -------
        predictions : pd.DataFrame or Dict[str, np.ndarray]
            Predictions for all labels
        """
        if not self.predictors:
            raise RuntimeError("Must call fit() before predict()")
        
        predictions_dict = {}
        
        for label in self.labels:
            if label not in self.predictors:
                raise RuntimeError(f"No predictor found for label: {label}")
            
            predictor = self.predictors[label]
            pred = predictor.predict(data)
            
            if isinstance(pred, pd.Series):
                pred = pred.values
            
            predictions_dict[label] = pred
        
        if as_pandas:
            return pd.DataFrame(predictions_dict, index=data.index)
        else:
            return predictions_dict
    
    def predict_proba(
        self,
        data: pd.DataFrame,
        as_multiclass: bool = True
    ) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """
        Predict class probabilities for classification labels.
        
        Only works for labels with problem_type='binary' or 'multiclass'.
        Regression labels will be skipped with a warning.
        
        Parameters
        ----------
        data : pd.DataFrame
            Features to predict on
        as_multiclass : bool
            If True, return DataFrame with probability columns.
            If False, return dict of {label: probability_df}
        
        Returns
        -------
        probabilities : pd.DataFrame or Dict[str, pd.DataFrame]
            Class probabilities for classification labels
        """
        if not self.predictors:
            raise RuntimeError("Must call fit() before predict_proba()")
        
        proba_dict = {}
        
        for label in self.labels:
            predictor = self.predictors[label]
            problem_type = self.problem_types[label]
            
            if problem_type == 'regression':
                logger.warning(
                    f"Skipping predict_proba for regression label: {label}"
                )
                continue
            
            proba = predictor.predict_proba(data)
            proba_dict[label] = proba
        
        if as_multiclass:
            # Flatten into single DataFrame with hierarchical columns
            all_proba = pd.DataFrame(index=data.index)
            for label, proba_df in proba_dict.items():
                for col in proba_df.columns:
                    all_proba[f"{label}_{col}"] = proba_df[col]
            return all_proba
        else:
            return proba_dict
    
    def leaderboard(
        self,
        label: Optional[str] = None,
        silent: bool = False
    ) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """
        Get leaderboard for one or all labels.
        
        Parameters
        ----------
        label : Optional[str]
            Specific label to get leaderboard for. If None, returns all.
        silent : bool
            If True, suppress leaderboard output
        
        Returns
        -------
        leaderboard : pd.DataFrame or Dict[str, pd.DataFrame]
            Model leaderboard(s)
        """
        if not self.predictors:
            raise RuntimeError("Must call fit() before leaderboard()")
        
        if label is not None:
            if label not in self.predictors:
                raise ValueError(f"No predictor found for label: {label}")
            return self.predictors[label].leaderboard(silent=silent)
        else:
            leaderboards = {}
            for label in self.labels:
                leaderboards[label] = self.predictors[label].leaderboard(silent=silent)
            return leaderboards
    
    def feature_importance(
        self,
        label: Optional[str] = None
    ) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """
        Get feature importance for one or all labels.
        
        Parameters
        ----------
        label : Optional[str]
            Specific label to get feature importance for. If None, returns all.
        
        Returns
        -------
        importance : pd.DataFrame or Dict[str, pd.DataFrame]
            Feature importance scores
        """
        if not self.predictors:
            raise RuntimeError("Must call fit() before feature_importance()")
        
        if label is not None:
            if label not in self.predictors:
                raise ValueError(f"No predictor found for label: {label}")
            return self.predictors[label].feature_importance(data=None)
        else:
            importances = {}
            for label in self.labels:
                importances[label] = self.predictors[label].feature_importance(data=None)
            return importances
    
    def save(self, path: Optional[str] = None) -> str:
        """
        Save all predictors to disk.
        
        Parameters
        ----------
        path : Optional[str]
            Base directory to save models. If None, uses self.base_path.
        
        Returns
        -------
        save_path : str
            Path where models were saved
        """
        if not self.predictors:
            raise RuntimeError("Must call fit() before save()")
        
        save_path = Path(path) if path else self.base_path
        if save_path is None:
            raise ValueError("Must provide path or set base_path during initialization")
        
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save metadata
        metadata = {
            'labels': self.labels,
            'problem_types': self.problem_types,
            'eval_metrics': self.eval_metrics,
            'verbosity': self.verbosity
        }
        
        import json
        with open(save_path / 'multilabel_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save each predictor
        for label, predictor in self.predictors.items():
            label_dir = save_path / f"predictor_{label}"
            label_dir.mkdir(parents=True, exist_ok=True)
            predictor.save(str(label_dir))
            logger.info(f"Saved predictor for label: {label}")
        
        logger.info(f"MultilabelPredictor saved to: {save_path}")
        return str(save_path)
    
    @classmethod
    def load(
        cls,
        path: str,
        verbosity: Optional[int] = None
    ) -> 'MultilabelPredictor':
        """
        Load MultilabelPredictor from disk.
        
        Parameters
        ----------
        path : str
            Base directory where models were saved
        verbosity : Optional[int]
            Override verbosity level from saved metadata
        
        Returns
        -------
        predictor : MultilabelPredictor
            Loaded multi-label predictor
        """
        load_path = Path(path)
        
        if not load_path.exists():
            raise ValueError(f"Path does not exist: {load_path}")
        
        # Load metadata
        import json
        with open(load_path / 'multilabel_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        # Create instance
        instance = cls(
            labels=metadata['labels'],
            problem_types=metadata['problem_types'],
            eval_metrics=metadata['eval_metrics'],
            verbosity=verbosity if verbosity is not None else metadata['verbosity'],
            path=str(load_path)
        )
        
        # Load each predictor
        for label in instance.labels:
            label_dir = load_path / f"predictor_{label}"
            if not label_dir.exists():
                logger.warning(f"Predictor directory not found for label: {label}")
                continue
            
            predictor = TabularPredictor.load(str(label_dir))
            instance.predictors[label] = predictor
            logger.info(f"Loaded predictor for label: {label}")
        
        logger.info(f"MultilabelPredictor loaded from: {load_path}")
        return instance
    
    def __repr__(self) -> str:
        """String representation."""
        status = "fitted" if self.predictors else "unfitted"
        return (
            f"MultilabelPredictor("
            f"labels={self.labels}, "
            f"problem_types={self.problem_types}, "
            f"status={status})"
        )
