"""
Orderbook ML Module for Freqtrade
=================================

A machine learning module that collects orderbook data, trains prediction models,
and provides predictions for Freqtrade trading strategies.

Usage:
    from orderbook_ml import OrderbookPredictor, OrderbookMLConfig

Orderbook collection is consolidated in the separate
user_data/custom_plugins/orderbook_collector/ plugin (app/freqtraderecorder).

Integration Path:
    Place this folder in: user_data/orderbook_ml/
    Import in strategy: from user_data.orderbook_ml import OrderbookPredictor
"""

from .predictor import OrderbookPredictor
from .config import OrderbookMLConfig
from .database import DatabaseManager
from .data_io import DataIO
from .features import FeatureEngine
from .trainer import ModelTrainer

__version__ = "0.1.0"
__module_name__ = "orderbook_ml"

__all__ = [
    "OrderbookPredictor",
    "OrderbookMLConfig",
    "DatabaseManager",
    "DataIO",
    "FeatureEngine",
    "ModelTrainer",
]
