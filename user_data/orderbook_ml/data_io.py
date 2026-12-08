import pandas as pd
import json
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class DataIO:
    @staticmethod
    def export_to_dataframe(orderbook_snapshots, max_depth=None):
        if not orderbook_snapshots:
            return pd.DataFrame()
        
        if max_depth is None:
            max_depth = max(
                max(len(snapshot.get('bids', [])), len(snapshot.get('asks', [])))
                for snapshot in orderbook_snapshots
            )
        
        records = []
        for snapshot in orderbook_snapshots:
            bids = snapshot['bids']
            asks = snapshot['asks']
            
            record = {
                'timestamp': pd.to_datetime(snapshot['timestamp']),
                'exchange': snapshot['exchange'],
                'symbol': snapshot['symbol']
            }
            
            for i in range(min(len(bids), max_depth)):
                record[f'bid_price_{i}'] = bids[i][0] if i < len(bids) else None
                record[f'bid_volume_{i}'] = bids[i][1] if i < len(bids) else None
            
            for i in range(min(len(asks), max_depth)):
                record[f'ask_price_{i}'] = asks[i][0] if i < len(asks) else None
                record[f'ask_volume_{i}'] = asks[i][1] if i < len(asks) else None
            
            records.append(record)
        
        df = pd.DataFrame(records)
        df.set_index('timestamp', inplace=True)
        return df
    
    @staticmethod
    def export_to_json(orderbook_snapshots, filepath):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            json.dump(orderbook_snapshots, f, indent=2)
        
        logger.info(f"Exported {len(orderbook_snapshots)} snapshots to JSON: {filepath}")
        return filepath
    
    @staticmethod
    def export_to_parquet(orderbook_snapshots, filepath):
        df = DataIO.export_to_dataframe(orderbook_snapshots)
        
        if df.empty:
            logger.warning("No data to export to parquet")
            return None
        
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        df.to_parquet(path, engine='pyarrow', compression='snappy')
        logger.info(f"Exported {len(df)} snapshots to Parquet: {filepath}")
        return filepath
    
    @staticmethod
    def export_to_feather(orderbook_snapshots, filepath):
        df = DataIO.export_to_dataframe(orderbook_snapshots)
        
        if df.empty:
            logger.warning("No data to export to feather")
            return None
        
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        df.reset_index().to_feather(path)
        logger.info(f"Exported {len(df)} snapshots to Feather: {filepath}")
        return filepath
    
    @staticmethod
    def import_from_json(filepath):
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        with open(path, 'r') as f:
            data = json.load(f)
        
        logger.info(f"Imported {len(data)} snapshots from JSON: {filepath}")
        return data
    
    @staticmethod
    def import_from_parquet(filepath):
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        df = pd.read_parquet(path, engine='pyarrow')
        logger.info(f"Imported {len(df)} records from Parquet: {filepath}")
        return df
    
    @staticmethod
    def import_from_feather(filepath):
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        df = pd.read_feather(path)
        logger.info(f"Imported {len(df)} records from Feather: {filepath}")
        return df
    
    @staticmethod
    def export(orderbook_snapshots, filepath, format='parquet'):
        if format == 'json':
            return DataIO.export_to_json(orderbook_snapshots, filepath)
        elif format == 'parquet':
            return DataIO.export_to_parquet(orderbook_snapshots, filepath)
        elif format == 'feather':
            return DataIO.export_to_feather(orderbook_snapshots, filepath)
        else:
            raise ValueError(f"Unsupported export format: {format}")
    
    @staticmethod
    def import_data(filepath, format='parquet'):
        if format == 'json':
            return DataIO.import_from_json(filepath)
        elif format == 'parquet':
            return DataIO.import_from_parquet(filepath)
        elif format == 'feather':
            return DataIO.import_from_feather(filepath)
        else:
            raise ValueError(f"Unsupported import format: {format}")
