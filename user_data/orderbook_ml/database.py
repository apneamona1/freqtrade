from sqlalchemy import Column, Integer, Float, String, DateTime, Text, create_engine
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import json

Base = declarative_base()


class OrderbookSnapshot(Base):
    __tablename__ = 'orderbook_snapshots'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    exchange = Column(String(50), nullable=False, index=True)
    symbol = Column(String(20), nullable=False, index=True)
    bids_json = Column(Text, nullable=False)
    asks_json = Column(Text, nullable=False)
    
    def to_dict(self):
        return {
            'id': self.id,
            'timestamp': self.timestamp.isoformat(),
            'exchange': self.exchange,
            'symbol': self.symbol,
            'bids': json.loads(str(self.bids_json)),
            'asks': json.loads(str(self.asks_json))
        }
    
    @classmethod
    def from_orderbook(cls, timestamp, exchange, symbol, bids, asks):
        return cls(
            timestamp=timestamp,
            exchange=exchange,
            symbol=symbol,
            bids_json=json.dumps(bids),
            asks_json=json.dumps(asks)
        )


class DatabaseManager:
    def __init__(self, database_url='sqlite:///orderbook_data.db'):
        self.engine = create_engine(database_url, echo=False)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
    
    def get_session(self):
        return self.Session()
    
    def save_orderbook(self, timestamp, exchange, symbol, bids, asks):
        session = self.get_session()
        try:
            snapshot = OrderbookSnapshot.from_orderbook(
                timestamp=timestamp,
                exchange=exchange,
                symbol=symbol,
                bids=bids,
                asks=asks
            )
            session.add(snapshot)
            session.commit()
            return snapshot.id
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()
    
    def get_orderbooks(self, exchange=None, symbol=None, start_time=None, end_time=None, limit=None):
        session = self.get_session()
        try:
            query = session.query(OrderbookSnapshot)
            
            if exchange:
                query = query.filter(OrderbookSnapshot.exchange == exchange)
            if symbol:
                query = query.filter(OrderbookSnapshot.symbol == symbol)
            if start_time:
                query = query.filter(OrderbookSnapshot.timestamp >= start_time)
            if end_time:
                query = query.filter(OrderbookSnapshot.timestamp <= end_time)
            
            query = query.order_by(OrderbookSnapshot.timestamp.asc())
            
            if limit:
                query = query.limit(limit)
            
            return [snapshot.to_dict() for snapshot in query.all()]
        finally:
            session.close()
    
    def count_orderbooks(self, exchange=None, symbol=None):
        session = self.get_session()
        try:
            query = session.query(OrderbookSnapshot)
            if exchange:
                query = query.filter(OrderbookSnapshot.exchange == exchange)
            if symbol:
                query = query.filter(OrderbookSnapshot.symbol == symbol)
            return query.count()
        finally:
            session.close()
    
    def delete_old_data(self, before_date):
        session = self.get_session()
        try:
            deleted = session.query(OrderbookSnapshot).filter(
                OrderbookSnapshot.timestamp < before_date
            ).delete()
            session.commit()
            return deleted
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()
