"""
Orderbook Collector - Database management
Handles PostgreSQL or SQLite connections and table management.
"""
import os
import logging
from typing import Optional
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.exc import SQLAlchemyError
from .models import Base, OrderbookSnapshot, OrderbookLevel

logger = logging.getLogger(__name__)


class OrderbookDatabase:
    """
    Manages database connections for orderbook data storage.
    
    Uses separate tables that don't interfere with Freqtrade's internal database.
    """
    
    def __init__(self, database_url: Optional[str] = None, echo: bool = False):
        """
        Initialize database connection.
        
        Args:
            database_url: PostgreSQL or SQLite connection string. Falls back to
                DATABASE_URL env var, then a local SQLite file.
            echo: Enable SQLAlchemy query logging
        """
        self.database_url = (
            database_url
            or os.getenv('DATABASE_URL')
            or 'sqlite:///user_data/orderbook.sqlite'
        )

        engine_kwargs = {"echo": echo, "pool_pre_ping": True}
        if self.database_url.startswith('sqlite'):
            # SQLite: no server pool; allow Freqtrade loop + collector thread access
            engine_kwargs['connect_args'] = {'check_same_thread': False}
        self.engine = create_engine(self.database_url, **engine_kwargs)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        logger.info(f"OrderbookDatabase initialized with database")
    
    def create_tables(self):
        """Create orderbook tables if they don't exist."""
        try:
            Base.metadata.create_all(bind=self.engine)
            logger.info("Database tables created successfully")
        except SQLAlchemyError as e:
            logger.error(f"Error creating database tables: {e}")
            raise
    
    def drop_tables(self):
        """Drop orderbook tables (use with caution)."""
        try:
            Base.metadata.drop_all(bind=self.engine)
            logger.info("Database tables dropped successfully")
        except SQLAlchemyError as e:
            logger.error(f"Error dropping database tables: {e}")
            raise
    
    def get_session(self) -> Session:
        """Get a new database session."""
        return self.SessionLocal()
    
    def test_connection(self) -> bool:
        """Test database connectivity."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Database connection test successful")
            return True
        except SQLAlchemyError as e:
            logger.error(f"Database connection test failed: {e}")
            return False
    
    def close(self):
        """Close database connection pool."""
        self.engine.dispose()
        logger.info("Database connection closed")
