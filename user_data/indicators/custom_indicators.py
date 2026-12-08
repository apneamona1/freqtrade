"""
Custom Indicators Module
========================
Place your custom indicators and functions here.
Freqtrade automatically adds user_data to PYTHONPATH, so you can import these
directly in your strategy using:

    from indicators.custom_indicators import custom_stoploss

Or if using the vendor folder in production:
    from freqtrade.vendor.indicators import custom_stoploss
"""

import pandas as pd
import numpy as np


def custom_stoploss(
    dataframe: pd.DataFrame, 
    period: int = 10, 
    multiplier: float = 3, 
    hardstop: float = -0.06, 
    column: str = "low"
) -> pd.DataFrame:
    """
    Custom ATR-based stoploss calculation.
    
    This is a placeholder for your production custom_stoploss function.
    Replace this with your actual implementation from:
    freqtrade/freqtrade/vendor/indicators.py
    
    Args:
        dataframe: OHLCV dataframe
        period: ATR calculation period
        multiplier: ATR multiplier for stoploss distance
        hardstop: Maximum stoploss percentage (e.g., -0.06 = -6%)
        column: Price column to use for stoploss calculation
        
    Returns:
        dataframe: With stoploss-related columns added
    """
    
    df = dataframe.copy()
    
    high = df["high"]
    low = df["low"]
    close = df["close"]
    
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    
    df["atr"] = atr
    df["atr_stoploss"] = df[column] - (atr * multiplier)
    df["atr_stoploss_pct"] = (df["atr_stoploss"] / close) - 1
    df["stoploss"] = df["atr_stoploss_pct"].clip(lower=hardstop)
    
    return df
