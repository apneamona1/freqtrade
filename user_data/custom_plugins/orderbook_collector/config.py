"""
Orderbook Collector - Configuration
Default settings and configuration helpers.
"""
import os
from typing import Dict, Any

DEFAULT_CONFIG: Dict[str, Any] = {
    'storage_mode': 'snapshot',
    'depth_limit': 20,
    'collection_interval': 60,
    'database_url': os.getenv('DATABASE_URL'),
}


def get_config(overrides: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Get configuration with optional overrides.
    
    Args:
        overrides: Dict of settings to override defaults
        
    Returns:
        Merged configuration dict
    """
    config = DEFAULT_CONFIG.copy()
    if overrides:
        config.update(overrides)
    return config
