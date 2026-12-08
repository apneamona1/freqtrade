"""
Example Freqtrade Strategy with Orderbook Data Collection
=========================================================
This is a template showing how to integrate the orderbook collector
into your Freqtrade trading strategy.

Copy this file and customize for your needs.
"""
import logging
from typing import Dict, Optional
from freqtrade.strategy import IStrategy
from pandas import DataFrame

logger = logging.getLogger(__name__)

try:
    from user_data.custom_plugins.orderbook_collector import (
        OrderbookCollector,
        OrderbookDatabase
    )
    ORDERBOOK_COLLECTOR_AVAILABLE = True
except ImportError:
    ORDERBOOK_COLLECTOR_AVAILABLE = False
    logger.warning("Orderbook collector plugin not available")


class OrderbookCollectorStrategy(IStrategy):
    """
    Example strategy that collects orderbook data during trading.
    
    This strategy:
    1. Collects orderbook snapshots on each bot loop
    2. Stores data in PostgreSQL for later ML training
    3. Uses Freqtrade's exchange instance (no extra API calls)
    
    Configuration required in config.json:
    {
        "orderbook_collector": {
            "enabled": true,
            "storage_mode": "snapshot",
            "depth_limit": 20
        }
    }
    """
    
    INTERFACE_VERSION = 3
    
    minimal_roi = {"0": 0.05}
    stoploss = -0.10
    timeframe = '5m'
    
    orderbook_db: Optional[OrderbookDatabase] = None
    orderbook_collector: Optional[OrderbookCollector] = None
    
    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self._init_orderbook_collector()
    
    def _init_orderbook_collector(self) -> None:
        """Initialize the orderbook collector if enabled."""
        if not ORDERBOOK_COLLECTOR_AVAILABLE:
            logger.warning("Orderbook collector not available - skipping initialization")
            return
        
        ob_config = self.config.get('orderbook_collector', {})
        if not ob_config.get('enabled', False):
            logger.info("Orderbook collector disabled in config")
            return
        
        try:
            self.orderbook_db = OrderbookDatabase()
            self.orderbook_db.create_tables()
            logger.info("Orderbook database initialized")
        except Exception as e:
            logger.error(f"Failed to initialize orderbook database: {e}")
            self.orderbook_db = None
    
    def bot_loop_start(self, current_time, **kwargs) -> None:
        """
        Called at the start of each bot loop iteration.
        Use this to collect orderbook data.
        """
        if not self.orderbook_db or not hasattr(self, 'dp'):
            return
        
        if self.orderbook_collector is None:
            try:
                ob_config = self.config.get('orderbook_collector', {})
                self.orderbook_collector = OrderbookCollector.from_freqtrade(
                    freqtrade_exchange=self.dp._exchange,
                    database=self.orderbook_db,
                    config={
                        'storage_mode': ob_config.get('storage_mode', 'snapshot'),
                        'depth_limit': ob_config.get('depth_limit', 20)
                    }
                )
                logger.info("Orderbook collector initialized with Freqtrade exchange")
            except Exception as e:
                logger.error(f"Failed to create orderbook collector: {e}")
                return
        
        for pair in self.dp.current_whitelist():
            try:
                self.orderbook_collector.collect_and_save(pair)
            except Exception as e:
                logger.debug(f"Failed to collect orderbook for {pair}: {e}")
    
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Add your indicators here."""
        return dataframe
    
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Define entry conditions here."""
        dataframe.loc[:, 'enter_long'] = 0
        return dataframe
    
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Define exit conditions here."""
        dataframe.loc[:, 'exit_long'] = 0
        return dataframe
