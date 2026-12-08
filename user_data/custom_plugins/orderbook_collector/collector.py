"""
Orderbook Collector - Main data collection logic
Fetches orderbook data from exchanges via CCXT and stores to database.
"""
import ccxt
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
from sqlalchemy.exc import SQLAlchemyError
from .database import OrderbookDatabase
from .models import OrderbookSnapshot, OrderbookLevel

logger = logging.getLogger(__name__)


class OrderbookCollector:
    """
    Collects orderbook data from cryptocurrency exchanges.
    
    Supports two storage modes:
    - 'snapshot': Store complete orderbook as JSON (efficient for ML)
    - 'levels': Store individual price levels (detailed analysis)
    """
    
    def __init__(
        self,
        exchange_id: str,
        database: OrderbookDatabase,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        config: Optional[Dict] = None,
        exchange_instance: Optional[Any] = None
    ):
        """
        Initialize the OrderbookCollector.
        
        Args:
            exchange_id: CCXT exchange identifier (e.g., 'binance', 'kraken')
            database: OrderbookDatabase instance for storage
            api_key: Optional API key for authenticated endpoints
            api_secret: Optional API secret for authenticated endpoints
            config: Configuration dict with 'storage_mode' and 'depth_limit'
            exchange_instance: Optional pre-configured exchange (from Freqtrade)
        """
        self.exchange_id = exchange_id
        self.database = database
        self.config = config or {}
        
        if exchange_instance is not None:
            self.exchange = exchange_instance
            logger.info(f"OrderbookCollector using provided exchange instance for {exchange_id}")
        else:
            try:
                exchange_class = getattr(ccxt, exchange_id)
            except AttributeError:
                raise ValueError(f"Exchange '{exchange_id}' not found in CCXT. Please check the exchange ID.")
            
            exchange_config: Dict = {
                'enableRateLimit': True,
            }
            
            if api_key and api_secret:
                exchange_config['apiKey'] = api_key
                exchange_config['secret'] = api_secret
            
            try:
                self.exchange = exchange_class(exchange_config)
            except Exception as e:
                raise ValueError(f"Failed to initialize exchange '{exchange_id}': {e}")
        
        self.storage_mode = self.config.get('storage_mode', 'snapshot')
        self.depth_limit = self.config.get('depth_limit', 20)
        
        logger.info(f"OrderbookCollector initialized for {exchange_id} with {self.storage_mode} mode")
    
    @classmethod
    def from_freqtrade(cls, freqtrade_exchange: Any, database: OrderbookDatabase, config: Optional[Dict] = None):
        """
        Create collector using Freqtrade's exchange instance.
        
        Args:
            freqtrade_exchange: Freqtrade's exchange object (has ._api for CCXT)
            database: OrderbookDatabase instance
            config: Optional configuration dict
        """
        ccxt_exchange = getattr(freqtrade_exchange, '_api', freqtrade_exchange)
        exchange_id = ccxt_exchange.id if hasattr(ccxt_exchange, 'id') else 'unknown'
        return cls(
            exchange_id=exchange_id,
            database=database,
            config=config,
            exchange_instance=ccxt_exchange
        )
    
    def _extract_timestamp(self, orderbook: Dict) -> tuple:
        """Extract timestamp from orderbook data, handling various formats."""
        if orderbook.get('timestamp') is not None:
            timestamp_ms = orderbook['timestamp']
            timestamp = datetime.utcfromtimestamp(timestamp_ms / 1000)
        elif orderbook.get('datetime'):
            try:
                dt = datetime.fromisoformat(orderbook['datetime'].replace('Z', '+00:00'))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                timestamp = dt.astimezone(timezone.utc).replace(tzinfo=None)
                timestamp_ms = int(dt.timestamp() * 1000)
            except (ValueError, TypeError) as e:
                logger.warning(f"Failed to parse datetime string '{orderbook.get('datetime')}': {e}. Using current time.")
                timestamp_ms = self.exchange.milliseconds()
                timestamp = datetime.utcfromtimestamp(timestamp_ms / 1000)
        else:
            timestamp_ms = self.exchange.milliseconds()
            timestamp = datetime.utcfromtimestamp(timestamp_ms / 1000)
            logger.warning(f"Orderbook missing timestamp, using current time: {timestamp}")
        
        return timestamp, timestamp_ms
    
    def fetch_orderbook(self, symbol: str, limit: Optional[int] = None) -> Dict:
        """Fetch orderbook from exchange."""
        try:
            limit = limit or self.depth_limit
            orderbook = self.exchange.fetch_order_book(symbol, limit=limit)
            logger.debug(f"Fetched orderbook for {symbol} on {self.exchange_id}")
            return orderbook
        except ccxt.NetworkError as e:
            logger.error(f"Network error fetching orderbook for {symbol}: {e}")
            raise
        except ccxt.ExchangeError as e:
            logger.error(f"Exchange error fetching orderbook for {symbol}: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error fetching orderbook for {symbol}: {e}")
            raise
    
    def save_orderbook_snapshot(self, symbol: str, orderbook: Dict) -> bool:
        """Save orderbook as a single JSON snapshot."""
        try:
            timestamp, timestamp_ms = self._extract_timestamp(orderbook)
            
            snapshot = OrderbookSnapshot(
                exchange=self.exchange_id,
                symbol=symbol,
                timestamp=timestamp,
                timestamp_ms=timestamp_ms,
                bids=orderbook['bids'][:self.depth_limit],
                asks=orderbook['asks'][:self.depth_limit]
            )
            
            session = self.database.get_session()
            try:
                session.add(snapshot)
                session.commit()
                logger.info(f"Saved orderbook snapshot for {symbol} at {timestamp}")
                return True
            except SQLAlchemyError as e:
                session.rollback()
                logger.error(f"Error saving orderbook snapshot: {e}")
                return False
            finally:
                session.close()
        except Exception as e:
            logger.error(f"Unexpected error in save_orderbook_snapshot: {e}")
            return False
    
    def save_orderbook_levels(self, symbol: str, orderbook: Dict) -> bool:
        """Save orderbook as individual price levels."""
        try:
            timestamp, timestamp_ms = self._extract_timestamp(orderbook)
            levels = []
            
            for level_idx, (price, amount) in enumerate(orderbook['bids'][:self.depth_limit]):
                levels.append(OrderbookLevel(
                    exchange=self.exchange_id,
                    symbol=symbol,
                    timestamp=timestamp,
                    timestamp_ms=timestamp_ms,
                    side='bid',
                    price=float(price),
                    amount=float(amount),
                    level=level_idx
                ))
            
            for level_idx, (price, amount) in enumerate(orderbook['asks'][:self.depth_limit]):
                levels.append(OrderbookLevel(
                    exchange=self.exchange_id,
                    symbol=symbol,
                    timestamp=timestamp,
                    timestamp_ms=timestamp_ms,
                    side='ask',
                    price=float(price),
                    amount=float(amount),
                    level=level_idx
                ))
            
            session = self.database.get_session()
            try:
                session.bulk_save_objects(levels)
                session.commit()
                logger.info(f"Saved {len(levels)} orderbook levels for {symbol} at {timestamp}")
                return True
            except SQLAlchemyError as e:
                session.rollback()
                logger.error(f"Error saving orderbook levels: {e}")
                return False
            finally:
                session.close()
        except Exception as e:
            logger.error(f"Unexpected error in save_orderbook_levels: {e}")
            return False
    
    def collect_and_save(self, symbol: str, limit: Optional[int] = None) -> bool:
        """Fetch and save orderbook data for a symbol."""
        try:
            orderbook = self.fetch_orderbook(symbol, limit)
            
            if self.storage_mode == 'snapshot':
                return self.save_orderbook_snapshot(symbol, orderbook)
            elif self.storage_mode == 'levels':
                return self.save_orderbook_levels(symbol, orderbook)
            else:
                logger.error(f"Invalid storage mode: {self.storage_mode}")
                return False
        except Exception as e:
            logger.error(f"Error in collect_and_save for {symbol}: {e}")
            return False
    
    def collect_multiple(self, symbols: List[str], limit: Optional[int] = None) -> Dict[str, bool]:
        """Collect orderbook data for multiple symbols."""
        results = {}
        for symbol in symbols:
            results[symbol] = self.collect_and_save(symbol, limit)
        return results
