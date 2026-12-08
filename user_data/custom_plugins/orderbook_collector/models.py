"""
Orderbook Collector - SQLAlchemy ORM models
Defines database schema for orderbook data storage.
"""
from sqlalchemy import Column, Integer, String, Float, DateTime, Index, BigInteger, JSON
from sqlalchemy.orm import declarative_base
from datetime import datetime, timezone

Base = declarative_base()


def utc_now() -> datetime:
    """Timezone-aware UTC timestamp for SQLAlchemy column defaults."""
    return datetime.now(timezone.utc)


class OrderbookSnapshot(Base):
    """
    Stores complete orderbook snapshots as JSON.
    Efficient for ML training and bulk analysis.
    """
    __tablename__ = 'orderbook_snapshots'
    
    id = Column(BigInteger, primary_key=True, autoincrement=True)
    exchange = Column(String(50), nullable=False, index=True)
    symbol = Column(String(20), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True, default=utc_now)
    timestamp_ms = Column(BigInteger, nullable=False)
    bids = Column(JSON, nullable=False)
    asks = Column(JSON, nullable=False)
    
    __table_args__ = (
        Index('idx_orderbook_exchange_symbol_timestamp', 'exchange', 'symbol', 'timestamp'),
        Index('idx_orderbook_timestamp', 'timestamp'),
    )
    
    def __repr__(self):
        return f"<OrderbookSnapshot(exchange='{self.exchange}', symbol='{self.symbol}', timestamp='{self.timestamp}')>"


class OrderbookLevel(Base):
    """
    Stores individual orderbook price levels.
    Better for granular SQL queries and detailed analysis.
    """
    __tablename__ = 'orderbook_levels'
    
    id = Column(BigInteger, primary_key=True, autoincrement=True)
    exchange = Column(String(50), nullable=False, index=True)
    symbol = Column(String(20), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    timestamp_ms = Column(BigInteger, nullable=False)
    side = Column(String(4), nullable=False)
    price = Column(Float, nullable=False)
    amount = Column(Float, nullable=False)
    level = Column(Integer, nullable=False)
    
    __table_args__ = (
        Index('idx_levels_exchange_symbol_timestamp_side', 'exchange', 'symbol', 'timestamp', 'side'),
        Index('idx_levels_timestamp_symbol', 'timestamp', 'symbol'),
    )
    
    def __repr__(self):
        return f"<OrderbookLevel(exchange='{self.exchange}', symbol='{self.symbol}', side='{self.side}', price={self.price})>"
