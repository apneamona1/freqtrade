"""
Custom Stoploss Indicators for AdvancedFreqAIStrategy
======================================================
ATR-based dynamic stoploss calculation.

Usage:
    from indicators.advanced_freqai import custom_stoploss
    
    # In populate_indicators:
    dataframe = custom_stoploss(dataframe, period=10, multiplier=3.0)
"""

import pandas as pd
import numpy as np


def custom_stoploss(
    dataframe: pd.DataFrame, 
    period: int = 10, 
    multiplier: float = 3.0, 
    hardstop: float = -0.06, 
    column: str = "low"
) -> pd.DataFrame:
    """
    Calculate ATR-based dynamic stoploss levels.
    
    Creates columns used by the strategy's custom_stoploss() callback
    to implement trailing ATR-based stops.
    
    Args:
        dataframe: OHLCV dataframe
        period: ATR calculation period (default: 10)
        multiplier: ATR multiplier for stoploss distance (default: 3.0)
        hardstop: Maximum stoploss percentage, e.g., -0.06 = -6% (default: -0.06)
        column: Price column to base stoploss on (default: "low")
        
    Returns:
        dataframe: With added columns:
            - atr: Average True Range
            - atr_stoploss: Absolute stoploss price
            - atr_stoploss_pct: Stoploss as percentage of close
            - stoploss: Final stoploss (clipped to hardstop)
    
    Example:
        >>> df = custom_stoploss(df, period=14, multiplier=2.5, hardstop=-0.05)
        >>> # Now df has 'stoploss' column for use in custom_stoploss callback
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
