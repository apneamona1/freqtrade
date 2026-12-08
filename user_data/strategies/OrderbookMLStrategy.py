"""
Example Freqtrade Strategy using Orderbook ML Module
====================================================

This strategy demonstrates how to integrate the orderbook_ml module
into a Freqtrade trading strategy.

Place this file in: user_data/strategies/OrderbookMLStrategy.py

Prerequisites:
- orderbook_ml module installed in user_data/orderbook_ml/
- Orderbook data collected using the collector
- A trained ML model
"""

import logging
from datetime import datetime
from typing import Dict, Optional

from freqtrade.strategy import IStrategy
from pandas import DataFrame

logger = logging.getLogger(__name__)

try:
    from user_data.orderbook_ml import OrderbookPredictor, OrderbookMLConfig
    ORDERBOOK_ML_AVAILABLE = True
except ImportError:
    logger.warning("orderbook_ml module not found. Install it in user_data/orderbook_ml/")
    ORDERBOOK_ML_AVAILABLE = False


class OrderbookMLStrategy(IStrategy):
    """
    A Freqtrade strategy that uses orderbook ML predictions.
    
    This strategy demonstrates:
    1. Loading the orderbook ML predictor
    2. Getting predictions for each trading pair
    3. Using predictions in buy/sell decisions
    """
    
    INTERFACE_VERSION = 3
    
    timeframe = '5m'
    
    can_short = False
    
    minimal_roi = {
        "0": 0.05,
        "30": 0.025,
        "60": 0.01,
        "120": 0
    }
    
    stoploss = -0.10
    
    trailing_stop = True
    trailing_stop_positive = 0.01
    trailing_stop_positive_offset = 0.02
    
    use_orderbook_ml = True
    ml_confidence_threshold = 0.6
    
    def __init__(self, config: dict) -> None:
        super().__init__(config)
        
        self.predictor: Optional[OrderbookPredictor] = None
        # Latest live predictions, refreshed in bot_loop_start (never during
        # populate_indicators, which must stay deterministic for backtesting).
        self._prediction_cache: Dict[str, Dict] = {}
        self._initialize_orderbook_ml()
    
    def _initialize_orderbook_ml(self) -> None:
        """Initialize the orderbook ML predictor."""
        if not ORDERBOOK_ML_AVAILABLE or not self.use_orderbook_ml:
            logger.info("Orderbook ML module disabled or not available")
            return
        
        try:
            ml_config = OrderbookMLConfig(config_dict={
                'exchange': self.config.get('exchange', {}).get('name', 'binance'),
                'trading_pairs': self.config.get('pair_whitelist', 
                                  self.config.get('exchange', {}).get('pair_whitelist', [])),
                'orderbook_ml': self.config.get('orderbook_ml', {
                    'enabled': True,
                    'database_url': 'sqlite:///user_data/orderbook_data.db',
                    'model_path': 'user_data/models/orderbook_model.pkl',
                    'prediction_target': 'direction',
                    'min_data_points': 100,
                })
            })
            
            self.predictor = OrderbookPredictor(ml_config)
            
            if self.predictor.load_model():
                logger.info("Orderbook ML predictor initialized successfully")
            else:
                logger.warning("No trained model found. Predictions will not be available.")
                
        except Exception as e:
            logger.error(f"Failed to initialize orderbook ML: {e}")
            self.predictor = None
    
    def get_ml_prediction(self, pair: str) -> Dict:
        """
        Get ML prediction for a trading pair.
        
        Returns:
            dict with keys: success, prediction, confidence
        """
        if self.predictor is None:
            return {'success': False, 'prediction': None, 'confidence': 0}
        
        try:
            exchange = self.config.get('exchange', {}).get('name', 'binance')
            result = self.predictor.get_prediction_for_strategy(exchange, pair)
            
            if result['success']:
                return {
                    'success': True,
                    'prediction': result['data']['prediction'],
                    'confidence': result['data'].get('confidence', 0),
                    'prediction_type': result['data'].get('prediction_type', 'direction')
                }
            else:
                return {'success': False, 'prediction': None, 'confidence': 0}
                
        except Exception as e:
            logger.debug(f"ML prediction error for {pair}: {e}")
            return {'success': False, 'prediction': None, 'confidence': 0}
    
    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """Refresh live predictions once per loop (network I/O belongs here)."""
        if self.predictor is None or self.dp is None:
            return
        for pair in self.dp.current_whitelist():
            self._prediction_cache[pair] = self.get_ml_prediction(pair)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Add the latest cached ML prediction without live network I/O."""

        ml_result = self._prediction_cache.get(
            metadata['pair'], {'success': False, 'prediction': 0, 'confidence': 0}
        )
        
        if ml_result['success']:
            dataframe['ml_prediction'] = ml_result['prediction']
            dataframe['ml_confidence'] = ml_result['confidence']
            
            logger.debug(
                f"{metadata['pair']}: ML prediction={ml_result['prediction']}, "
                f"confidence={ml_result['confidence']:.2%}"
            )
        else:
            dataframe['ml_prediction'] = 0
            dataframe['ml_confidence'] = 0
        
        return dataframe
    
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Define entry conditions using ML predictions.
        
        Entry when:
        - ML predicts upward movement (prediction = 1)
        - Confidence is above threshold
        """
        dataframe.loc[
            (
                (dataframe['ml_prediction'] == 1) &
                (dataframe['ml_confidence'] >= self.ml_confidence_threshold)
            ),
            'enter_long'
        ] = 1
        
        return dataframe
    
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Define exit conditions using ML predictions.
        
        Exit when:
        - ML predicts downward movement (prediction = 0)
        - Confidence is above threshold
        """
        dataframe.loc[
            (
                (dataframe['ml_prediction'] == 0) &
                (dataframe['ml_confidence'] >= self.ml_confidence_threshold)
            ),
            'exit_long'
        ] = 1
        
        return dataframe
    
    def confirm_trade_entry(self, pair: str, order_type: str, amount: float,
                           rate: float, time_in_force: str, current_time: datetime,
                           entry_tag: Optional[str], side: str, **kwargs) -> bool:
        """
        Additional confirmation using fresh ML prediction.
        """
        if self.predictor is None:
            return True
        
        ml_result = self.get_ml_prediction(pair)
        
        if ml_result['success']:
            if side == 'long' and ml_result['prediction'] == 1:
                return ml_result['confidence'] >= self.ml_confidence_threshold
            elif side == 'short' and ml_result['prediction'] == 0:
                return ml_result['confidence'] >= self.ml_confidence_threshold
        
        return True
