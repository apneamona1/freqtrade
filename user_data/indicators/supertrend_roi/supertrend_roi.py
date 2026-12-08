"""
Supertrend-based Stop Loss & Buy Price Indicators
Optimized with Numba JIT compilation for Freqtrade

Indicators:
    - custom_stoploss: Trailing stop that ratchets UP, resets on breach
    - custom_buy_price: Buy target that ratchets DOWN, hunting for dips
    - supertrend_bands: Original Supertrend upper/lower bands
"""
import pandas as pd
import numpy as np
from numba import njit


@njit(cache=True)
def _calculate_true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Calculate True Range (Numba optimized)"""
    n = len(high)
    tr = np.empty(n)
    tr[0] = high[0] - low[0]
    
    for i in range(1, n):
        tr1 = high[i] - low[i]
        tr2 = abs(high[i] - close[i - 1])
        tr3 = abs(low[i] - close[i - 1])
        tr[i] = max(tr1, tr2, tr3)
    
    return tr


@njit(cache=True)
def _calculate_ewm_atr(true_range: np.ndarray, period: int) -> np.ndarray:
    """Calculate EWM ATR (Numba optimized)"""
    n = len(true_range)
    alpha = 1.0 / period
    atr = np.empty(n)
    atr[0] = true_range[0]
    
    for i in range(1, n):
        atr[i] = alpha * true_range[i] + (1 - alpha) * atr[i - 1]
    
    return atr


@njit(cache=True)
def _custom_stoploss_loop(basic_lb: np.ndarray, close: np.ndarray, 
                          hardstop: np.ndarray, period: int) -> np.ndarray:
    """
    Custom Stoploss calculation loop (Numba optimized)
    Lower band logic - trails UP, resets on breach
    """
    n = len(basic_lb)
    final_lb = hardstop.copy()
    
    for i in range(period, n):
        if basic_lb[i] > final_lb[i - 1]:
            final_lb[i] = basic_lb[i]
        elif close[i - 1] < final_lb[i - 1]:
            final_lb[i] = basic_lb[i]
        else:
            final_lb[i] = final_lb[i - 1]
    
    return final_lb


@njit(cache=True)
def _custom_buy_price_loop(basic_ub: np.ndarray, close: np.ndarray,
                           hardcap: np.ndarray, period: int) -> np.ndarray:
    """
    Custom Buy Price calculation loop (Numba optimized)
    Upper band logic inverted - trails DOWN, resets on breakout
    """
    n = len(basic_ub)
    final_ub = hardcap.copy()
    
    for i in range(period, n):
        if basic_ub[i] < final_ub[i - 1]:
            final_ub[i] = basic_ub[i]
        elif close[i - 1] > final_ub[i - 1]:
            final_ub[i] = basic_ub[i]
        else:
            final_ub[i] = final_ub[i - 1]
    
    return final_ub


@njit(cache=True)
def _supertrend_bands_loop(basic_ub: np.ndarray, basic_lb: np.ndarray,
                           close: np.ndarray, period: int) -> tuple:
    """Supertrend bands calculation loop (Numba optimized)"""
    n = len(basic_ub)
    final_ub = np.zeros(n)
    final_lb = np.zeros(n)
    
    for i in range(period, n):
        if basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]:
            final_ub[i] = basic_ub[i]
        else:
            final_ub[i] = final_ub[i - 1]
        
        if basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]:
            final_lb[i] = basic_lb[i]
        else:
            final_lb[i] = final_lb[i - 1]
    
    return final_ub, final_lb


def calculate_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 10) -> np.ndarray:
    """
    Calculate Average True Range using Numba-optimized functions
    
    Args:
        high: High prices as numpy array
        low: Low prices as numpy array
        close: Close prices as numpy array
        period: ATR period (default 10)
    
    Returns:
        ATR values as numpy array
    """
    tr = _calculate_true_range(high, low, close)
    atr = _calculate_ewm_atr(tr, period)
    return atr


def custom_stoploss(dataframe: pd.DataFrame, period: int = 10, multiplier: float = 3, 
                    hardstop: float = -0.06, column: str = "low") -> pd.DataFrame:
    """
    Custom Stoploss Indicator (Lower Band Logic) - Numba Optimized
    
    Behavior:
        - Trails UP with price gains (ratchets upward)
        - Resets when price closes below the band
        - Has a hardstop floor to prevent being too far from price
    
    Args:
        dataframe: OHLCV DataFrame with 'high', 'low', 'close' columns
        period: ATR period (default 10)
        multiplier: ATR multiplier for band width (default 3)
        hardstop: Hardstop floor as percentage (default -0.06 = 6% below)
        column: Column to use for hardstop calculation (default "low")
    
    Returns:
        DataFrame with 'stoploss' column
    
    Example:
        stoploss_df = custom_stoploss(dataframe, period=10, multiplier=3)
        dataframe['trailing_stop'] = stoploss_df['stoploss']
    """
    high = dataframe['high'].values.astype(np.float64)
    low = dataframe['low'].values.astype(np.float64)
    close = dataframe['close'].values.astype(np.float64)
    col_vals = dataframe[column].values.astype(np.float64)
    
    atr = calculate_atr(high, low, close, period)
    
    mid = (high + low) / 2
    basic_lb = mid - multiplier * atr
    hardstop_vals = col_vals * (1 + hardstop)
    
    basic_lb = np.maximum(basic_lb, hardstop_vals)
    
    final_lb = _custom_stoploss_loop(basic_lb, close, hardstop_vals, period)
    
    return pd.DataFrame(index=dataframe.index, data={'stoploss': final_lb})


def custom_buy_price(dataframe: pd.DataFrame, period: int = 10, multiplier: float = 3,
                     hardcap: float = 0.06, column: str = "high") -> pd.DataFrame:
    """
    Custom Buy Price Indicator (Upper Band Logic - Inverted) - Numba Optimized
    
    Behavior:
        - Trails DOWN hunting for lower prices (ratchets downward)
        - Resets when price closes above the band
        - Has a hardcap ceiling to prevent chasing too far
    
    Args:
        dataframe: OHLCV DataFrame with 'high', 'low', 'close' columns
        period: ATR period (default 10)
        multiplier: ATR multiplier for band width (default 3)
        hardcap: Hardcap ceiling as percentage (default 0.06 = 6% above)
        column: Column to use for hardcap calculation (default "high")
    
    Returns:
        DataFrame with 'buy_price' column
    
    Example:
        buy_df = custom_buy_price(dataframe, period=10, multiplier=2)
        dataframe['buy_target'] = buy_df['buy_price']
    """
    high = dataframe['high'].values.astype(np.float64)
    low = dataframe['low'].values.astype(np.float64)
    close = dataframe['close'].values.astype(np.float64)
    col_vals = dataframe[column].values.astype(np.float64)
    
    atr = calculate_atr(high, low, close, period)
    
    mid = (high + low) / 2
    basic_ub = mid + multiplier * atr
    hardcap_vals = col_vals * (1 + hardcap)
    
    basic_ub = np.minimum(basic_ub, hardcap_vals)
    
    final_ub = _custom_buy_price_loop(basic_ub, close, hardcap_vals, period)
    
    return pd.DataFrame(index=dataframe.index, data={'buy_price': final_ub})


def supertrend_bands(dataframe: pd.DataFrame, period: int = 10, multiplier: float = 3) -> pd.DataFrame:
    """
    Full Supertrend-style bands (both upper and lower) - Numba Optimized
    
    Args:
        dataframe: OHLCV DataFrame with 'high', 'low', 'close' columns
        period: ATR period (default 10)
        multiplier: ATR multiplier for band width (default 3)
    
    Returns:
        DataFrame with 'upper_band' and 'lower_band' columns
    
    Example:
        bands = supertrend_bands(dataframe, period=10, multiplier=3)
        dataframe['st_upper'] = bands['upper_band']
        dataframe['st_lower'] = bands['lower_band']
    """
    high = dataframe['high'].values.astype(np.float64)
    low = dataframe['low'].values.astype(np.float64)
    close = dataframe['close'].values.astype(np.float64)
    
    atr = calculate_atr(high, low, close, period)
    
    mid = (high + low) / 2
    basic_ub = mid + multiplier * atr
    basic_lb = mid - multiplier * atr
    
    final_ub, final_lb = _supertrend_bands_loop(basic_ub, basic_lb, close, period)
    
    return pd.DataFrame(index=dataframe.index, data={
        'upper_band': final_ub,
        'lower_band': final_lb
    })
