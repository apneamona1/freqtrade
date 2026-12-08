"""
Orderbook Collector Plugin for Freqtrade
=========================================
Collects and stores orderbook data from exchanges for ML training and analysis.

Usage within Freqtrade:
    from user_data.custom_plugins.orderbook_collector import (
        OrderbookCollector,
        OrderbookDatabase,
        OrderbookSnapshot,
        OrderbookLevel
    )

Version: 0.1.0
"""

from .collector import OrderbookCollector
from .database import OrderbookDatabase
from .models import OrderbookSnapshot, OrderbookLevel

__version__ = "0.1.0"
__plugin_name__ = "orderbook_collector"
__all__ = ["OrderbookCollector", "OrderbookDatabase", "OrderbookSnapshot", "OrderbookLevel"]
