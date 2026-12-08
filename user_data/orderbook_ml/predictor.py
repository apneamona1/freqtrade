import logging
from datetime import datetime, timezone
import numpy as np
from .trainer import ModelTrainer
from .database import DatabaseManager
from .features import FeatureEngine
from .data_io import DataIO

logger = logging.getLogger(__name__)


class OrderbookPredictor:
    def __init__(self, config, database_manager=None):
        self.config = config
        self.trainer = ModelTrainer(config)
        
        database_url = config.ml_config.get('database_url', 'sqlite:///orderbook_data.db')
        self.db = database_manager or DatabaseManager(database_url)
        
        self.model_loaded = False
        self.last_train_time = None
    
    def load_model(self, filepath=None):
        try:
            self.trainer.load_model(filepath)
            self.model_loaded = True
            logger.info("Model loaded successfully")
            return True
        except FileNotFoundError:
            logger.warning("Model file not found. Train a model first.")
            return False
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def train_model(self, exchange=None, symbol=None, start_time=None, end_time=None):
        logger.info("Fetching orderbook data for training...")
        
        orderbook_snapshots = self.db.get_orderbooks(
            exchange=exchange,
            symbol=symbol,
            start_time=start_time,
            end_time=end_time
        )
        
        if not orderbook_snapshots:
            raise ValueError("No orderbook data available for training")
        
        logger.info(f"Training on {len(orderbook_snapshots)} orderbook snapshots")
        
        metrics = self.trainer.train(orderbook_snapshots)
        
        self.trainer.save_model()
        self.model_loaded = True
        self.last_train_time = datetime.now(timezone.utc)
        
        logger.info("Model training completed and saved")
        return metrics
    
    def predict(self, recent_orderbooks, return_confidence=False):
        if not self.model_loaded:
            logger.warning("Model not loaded. Attempting to load...")
            if not self.load_model():
                raise RuntimeError("No trained model available. Train a model first.")
        
        if not recent_orderbooks:
            raise ValueError("No orderbook data provided for prediction")
        
        try:
            df = self.trainer.prepare_data(
                recent_orderbooks,
                handle_missing=self.config.ml_config.get('handle_missing_data', 'forward_fill')
            )
            
            if df.empty:
                logger.warning("Insufficient data after preparation")
                return None
            
            latest_features = df[self.trainer.feature_columns].iloc[-1:]
            
            if self.trainer.model is None:
                raise RuntimeError("Model is not available")
            
            prediction = self.trainer.model.predict(latest_features)[0]
            
            result = {
                'prediction': prediction,
                'timestamp': datetime.now(timezone.utc).isoformat(),
                'prediction_type': self.trainer.prediction_target
            }
            
            if return_confidence and hasattr(self.trainer.model, 'predict_proba'):
                probabilities = self.trainer.model.predict_proba(latest_features)[0]
                result['confidence'] = float(np.max(probabilities))
                result['probabilities'] = probabilities.tolist()
            
            logger.debug(f"Prediction: {prediction}")
            return result
        
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return None
    
    def predict_from_db(self, exchange, symbol, window_size=None, return_confidence=False):
        window_size = window_size or self.trainer.feature_window * 2
        
        recent_orderbooks = self.db.get_orderbooks(
            exchange=exchange,
            symbol=symbol,
            limit=window_size
        )
        
        if not recent_orderbooks:
            logger.warning(f"No recent orderbook data found for {exchange}:{symbol}")
            return None
        
        return self.predict(recent_orderbooks, return_confidence=return_confidence)
    
    def should_retrain(self):
        if not self.last_train_time:
            return True
        
        retrain_interval = self.config.ml_config.get('retrain_interval', 3600)
        elapsed = (datetime.now(timezone.utc) - self.last_train_time).total_seconds()
        
        return elapsed >= retrain_interval
    
    def get_prediction_for_strategy(self, exchange, symbol):
        try:
            prediction_result = self.predict_from_db(
                exchange=exchange,
                symbol=symbol,
                return_confidence=True
            )
            
            if prediction_result is None:
                return {
                    'success': False,
                    'error': 'No prediction available',
                    'data': None
                }
            
            return {
                'success': True,
                'error': None,
                'data': prediction_result
            }
        
        except Exception as e:
            logger.error(f"Error getting prediction for strategy: {e}")
            return {
                'success': False,
                'error': str(e),
                'data': None
            }
