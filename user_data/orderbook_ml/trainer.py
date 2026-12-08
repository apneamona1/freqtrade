import pickle
from pathlib import Path
import logging
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error
import numpy as np
from .features import FeatureEngine
from .data_io import DataIO

logger = logging.getLogger(__name__)


class ModelTrainer:
    def __init__(self, config):
        self.config = config
        self.model_type = config.ml_config.get('model_type', 'random_forest')
        self.prediction_target = config.ml_config.get('prediction_target', 'direction')
        self.feature_window = config.ml_config.get('feature_window', 10)
        self.model_path = config.ml_config.get('model_path', 'models/orderbook_model.pkl')
        self.model = None
        self.feature_columns = FeatureEngine.get_feature_columns()
    
    def _create_model(self):
        if self.prediction_target == 'direction':
            if self.model_type == 'random_forest':
                return RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
            elif self.model_type == 'gradient_boosting':
                return GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)
            elif self.model_type == 'linear':
                return LogisticRegression(max_iter=1000, random_state=42)
        else:
            if self.model_type == 'random_forest':
                return RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
            elif self.model_type == 'linear':
                return LinearRegression()
        
        raise ValueError(f"Invalid model type: {self.model_type}")
    
    def prepare_data(self, orderbook_snapshots, handle_missing='forward_fill'):
        df = DataIO.export_to_dataframe(orderbook_snapshots)
        
        if df.empty:
            raise ValueError("No data available for training")
        
        df = FeatureEngine.create_features(df, window_size=self.feature_window)
        df = FeatureEngine.create_target(df, target_type=self.prediction_target)
        
        if handle_missing == 'drop':
            df = df.dropna()
        elif handle_missing == 'forward_fill':
            df = df.ffill().bfill()
        elif handle_missing == 'interpolate':
            df = df.interpolate(method='linear').bfill()
        
        missing_cols = [col for col in self.feature_columns if col not in df.columns]
        if missing_cols:
            logger.warning(f"Missing feature columns: {missing_cols}")
            for col in missing_cols:
                df[col] = 0
        
        df = df.dropna(subset=['target'])
        
        return df
    
    def train(self, orderbook_snapshots, test_size=0.2):
        logger.info(f"Starting model training with {len(orderbook_snapshots)} snapshots")
        
        df = self.prepare_data(
            orderbook_snapshots,
            handle_missing=self.config.ml_config.get('handle_missing_data', 'forward_fill')
        )
        
        if len(df) < self.config.ml_config.get('min_data_points', 100):
            raise ValueError(
                f"Insufficient data for training. Need at least "
                f"{self.config.ml_config.get('min_data_points', 100)} points, got {len(df)}"
            )
        
        X = df[self.feature_columns]
        y = df['target']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, shuffle=False
        )
        
        self.model = self._create_model()
        
        logger.info(f"Training {self.model_type} model for {self.prediction_target} prediction")
        self.model.fit(X_train, y_train)
        
        train_predictions = self.model.predict(X_train)
        test_predictions = self.model.predict(X_test)
        
        metrics = {}
        if self.prediction_target == 'direction':
            metrics['train_accuracy'] = accuracy_score(y_train, train_predictions)
            metrics['test_accuracy'] = accuracy_score(y_test, test_predictions)
            logger.info(f"Train accuracy: {metrics['train_accuracy']:.4f}")
            logger.info(f"Test accuracy: {metrics['test_accuracy']:.4f}")
        else:
            metrics['train_mse'] = mean_squared_error(y_train, train_predictions)
            metrics['test_mse'] = mean_squared_error(y_test, test_predictions)
            metrics['train_mae'] = mean_absolute_error(y_train, train_predictions)
            metrics['test_mae'] = mean_absolute_error(y_test, test_predictions)
            logger.info(f"Train MSE: {metrics['train_mse']:.4f}, MAE: {metrics['train_mae']:.4f}")
            logger.info(f"Test MSE: {metrics['test_mse']:.4f}, MAE: {metrics['test_mae']:.4f}")
        
        return metrics
    
    def save_model(self, filepath=None):
        if self.model is None:
            raise ValueError("No model to save. Train a model first.")
        
        filepath = filepath or self.model_path
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'prediction_target': self.prediction_target,
            'feature_columns': self.feature_columns,
            'feature_window': self.feature_window
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {filepath}")
        return filepath
    
    def load_model(self, filepath=None):
        filepath = filepath or self.model_path
        path = Path(filepath)
        
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.model_type = model_data['model_type']
        self.prediction_target = model_data['prediction_target']
        self.feature_columns = model_data['feature_columns']
        self.feature_window = model_data['feature_window']
        
        logger.info(f"Model loaded from {filepath}")
        return self.model
