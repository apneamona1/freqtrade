"""
Supertrend ROI - Custom Indicators Package
Numba-optimized trailing stoploss and buy price indicators

Usage in Freqtrade strategy:
    from indicators.supertrend_roi import custom_stoploss, custom_buy_price, supertrend_bands
    
    # In populate_indicators():
    stoploss_df = custom_stoploss(dataframe, period=10, multiplier=3)
    dataframe['trailing_stop'] = stoploss_df['stoploss']
"""

from indicators.supertrend_roi.supertrend_roi import (
    custom_stoploss,
    custom_buy_price,
    supertrend_bands,
    calculate_atr,
)

__version__ = "1.0.0"
__author__ = "Custom"

__all__ = [
    "custom_stoploss",
    "custom_buy_price", 
    "supertrend_bands",
    "calculate_atr",
]
