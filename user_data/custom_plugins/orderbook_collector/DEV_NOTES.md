# Orderbook Collector - Development Notes

## Overview
This plugin collects orderbook data from cryptocurrency exchanges for ML training and analysis.

## Architecture

### Files
- `__init__.py` - Package exports and version
- `collector.py` - Main OrderbookCollector class with CCXT integration
- `database.py` - OrderbookDatabase for PostgreSQL management
- `models.py` - SQLAlchemy ORM models (OrderbookSnapshot, OrderbookLevel)
- `config.py` - Configuration helpers and defaults

### Key Classes

#### OrderbookCollector
- Fetches orderbook via CCXT or Freqtrade's exchange
- Supports standalone mode (own CCXT instance) or Freqtrade mode (shared exchange)
- Two storage modes: 'snapshot' (JSON) or 'levels' (individual rows)
- Robust timestamp handling with multiple fallbacks

#### OrderbookDatabase
- Manages PostgreSQL connections via SQLAlchemy
- Creates/drops tables safely
- Provides session management for queries

### Storage Modes
1. **Snapshot Mode** (recommended for ML)
   - Stores entire orderbook as JSON in single row
   - Efficient for bulk loading into ML frameworks
   - Less database space

2. **Levels Mode** (for SQL analysis)
   - Stores each price level as separate row
   - Better for SQL queries on specific levels
   - More granular but uses more space

## Integration with Freqtrade

### Using Freqtrade's Exchange
```python
collector = OrderbookCollector.from_freqtrade(
    freqtrade_exchange=self.dp._exchange,
    database=self.orderbook_db,
    config={'storage_mode': 'snapshot', 'depth_limit': 20}
)
```

### Strategy Callbacks
Best integration point is `bot_loop_start()` which runs each iteration.

## Database Schema

### orderbook_snapshots
- id (BigInteger, PK)
- exchange (String)
- symbol (String)
- timestamp (DateTime)
- timestamp_ms (BigInteger)
- bids (JSON)
- asks (JSON)

### orderbook_levels
- id (BigInteger, PK)
- exchange, symbol, timestamp, timestamp_ms
- side ('bid'/'ask')
- price (Float)
- amount (Float)
- level (Integer, 0=best)

## Development Tasks

### Completed
- [x] Core collector implementation
- [x] Database management
- [x] Robust timestamp handling (handles missing/malformed timestamps)
- [x] Error handling for exchange initialization
- [x] Freqtrade integration helpers
- [x] Example strategy template

### Future Enhancements
- [ ] Add ML feature engineering utilities
- [ ] WebSocket streaming support for real-time collection
- [ ] Data export utilities (pandas, numpy formats)
- [ ] Automatic data cleanup/archival
- [ ] Database connection pooling settings documentation
- [ ] Unit tests for timestamp edge cases

## Debugging Tips

### Common Issues
1. **Database connection fails**: Check DATABASE_URL environment variable
2. **Exchange not found**: Verify exchange_id matches CCXT naming
3. **Timestamp errors**: All timestamp code now has fallbacks, check logs for warnings

### Logging
Enable debug logging to see detailed collection info:
```python
import logging
logging.getLogger('user_data.custom_plugins.orderbook_collector').setLevel(logging.DEBUG)
```

## Testing

### Standalone Test
```python
from user_data.custom_plugins.orderbook_collector import OrderbookCollector, OrderbookDatabase

db = OrderbookDatabase()
db.create_tables()
db.test_connection()

collector = OrderbookCollector('binance', db, config={'depth_limit': 10})
collector.collect_and_save('BTC/USDT')
```

### Query Data
```python
from user_data.custom_plugins.orderbook_collector import OrderbookSnapshot

session = db.get_session()
snapshots = session.query(OrderbookSnapshot).filter_by(symbol='BTC/USDT').all()
```

## Version History

### v0.1.0 (Initial)
- Core functionality implemented
- Snapshot and levels storage modes
- Robust timestamp handling
- Freqtrade integration support
