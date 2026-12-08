import json
from jsonschema import validate, ValidationError
from pathlib import Path


class OrderbookMLConfig:
    SCHEMA = {
        "type": "object",
        "properties": {
            "exchange": {"type": "string"},
            "trading_pairs": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1
            },
            "orderbook_ml": {
                "type": "object",
                "properties": {
                    "enabled": {"type": "boolean"},
                    "collection_interval": {"type": "integer"},
                    "orderbook_depth": {"type": "integer"},
                    "database_url": {"type": "string"},
                    "min_data_points": {"type": "integer"},
                    "model_type": {"type": "string", "enum": ["random_forest", "gradient_boosting", "linear"]},
                    "prediction_target": {"type": "string", "enum": ["price", "direction", "volatility"]},
                    "feature_window": {"type": "integer"},
                    "retrain_interval": {"type": "integer"},
                    "model_path": {"type": "string"},
                    "data_export_path": {"type": "string"},
                    "export_format": {"type": "string", "enum": ["json", "parquet", "feather"]},
                    "handle_missing_data": {"type": "string", "enum": ["drop", "forward_fill", "interpolate"]}
                },
                "required": ["enabled"]
            }
        },
        "required": ["exchange", "orderbook_ml"]
    }
    
    DEFAULT_CONFIG = {
        "orderbook_ml": {
            "enabled": True,
            "collection_interval": 60,
            "orderbook_depth": 20,
            "database_url": "sqlite:///orderbook_data.db",
            "min_data_points": 100,
            "model_type": "random_forest",
            "prediction_target": "direction",
            "feature_window": 10,
            "retrain_interval": 3600,
            "model_path": "models/orderbook_model.pkl",
            "data_export_path": "data/orderbook_export",
            "export_format": "parquet",
            "handle_missing_data": "forward_fill"
        }
    }
    
    def __init__(self, config_path=None, config_dict=None):
        if config_path:
            self.config = self.load_from_file(config_path)
        elif config_dict:
            self.config = config_dict
        else:
            self.config = {}
        
        self._apply_defaults()
        self.validate()
    
    def load_from_file(self, config_path):
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(path, 'r') as f:
            return json.load(f)
    
    def _apply_defaults(self):
        if 'orderbook_ml' not in self.config:
            self.config['orderbook_ml'] = {}
        
        for key, value in self.DEFAULT_CONFIG['orderbook_ml'].items():
            if key not in self.config['orderbook_ml']:
                self.config['orderbook_ml'][key] = value
    
    def validate(self):
        try:
            validate(instance=self.config, schema=self.SCHEMA)
        except ValidationError as e:
            raise ValueError(f"Configuration validation failed: {e.message}")
    
    def get(self, key, default=None):
        keys = key.split('.')
        value = self.config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
            if value is None:
                return default
        return value
    
    def save(self, config_path):
        path = Path(config_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            json.dump(self.config, f, indent=2)
    
    @property
    def exchange(self):
        return self.config.get('exchange', 'binance')
    
    @property
    def trading_pairs(self):
        return self.config.get('trading_pairs', [])
    
    @property
    def ml_config(self):
        return self.config.get('orderbook_ml', {})
