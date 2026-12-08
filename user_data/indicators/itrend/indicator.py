"""
Ehler's Instantaneous Trendline (ITrend) Indicator
===================================================
High-performance implementation optimized for Freqtrade integration.

Based on John Ehlers' "Cybernetic Analysis for Stocks and Futures" (Figure 3.4)

Mathematical formulation:
- Smoothing Factor: α = 2 / (n + 1) where n is the Length/period
- For t < 6: IT = (X[t] + 2*X[t-1] + X[t-2]) / 4
- For t >= 6: IT = (α - α²/4)*X[t] + (α²/2)*X[t-1] - (α - 3α²/4)*X[t-2] 
                   + 2*(1-α)*IT[t-1] - (1-α)²*IT[t-2]
- Trigger Line: Trig = 2*IT[t] - IT[t-2]
"""

import numpy as np
import pandas as pd
from typing import Tuple

try:
    from numba import jit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


@jit(nopython=True, cache=True, fastmath=True)
def _itrend_core(data: np.ndarray, alpha: float) -> np.ndarray:
    """
    JIT-compiled core ITrend calculation for maximum performance.
    
    Uses Numba's nopython mode with caching and fastmath for optimal speed.
    This achieves near-C performance while maintaining Python simplicity.
    
    Args:
        data: Input price data as 1D numpy array (float64)
        alpha: Smoothing factor = 2 / (length + 1)
    
    Returns:
        ITrend values as numpy array
    """
    n = len(data)
    itrend = np.zeros(n, dtype=np.float64)
    
    if n < 3:
        return itrend
    
    alpha_sq = alpha * alpha
    coef_x0 = alpha - alpha_sq / 4.0
    coef_x1 = alpha_sq / 2.0
    coef_x2 = -(alpha - 3.0 * alpha_sq / 4.0)
    coef_it1 = 2.0 * (1.0 - alpha)
    coef_it2 = -(1.0 - alpha) * (1.0 - alpha)
    
    for t in range(2, min(6, n)):
        itrend[t] = (data[t] + 2.0 * data[t-1] + data[t-2]) / 4.0
    
    for t in range(6, n):
        itrend[t] = (coef_x0 * data[t] + 
                     coef_x1 * data[t-1] + 
                     coef_x2 * data[t-2] + 
                     coef_it1 * itrend[t-1] + 
                     coef_it2 * itrend[t-2])
    
    return itrend


@jit(nopython=True, cache=True, fastmath=True)
def _trigger_line(itrend: np.ndarray) -> np.ndarray:
    """
    JIT-compiled Trigger Line calculation.
    
    Trigger = 2 * IT[t] - IT[t-2]
    
    Args:
        itrend: ITrend values array
    
    Returns:
        Trigger line values as numpy array
    """
    n = len(itrend)
    trigger = np.zeros(n, dtype=np.float64)
    
    for t in range(2, n):
        trigger[t] = 2.0 * itrend[t] - itrend[t-2]
    
    return trigger


def calculate_itrend(data: np.ndarray, length: int = 9) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate Ehler's Instantaneous Trendline and Trigger Line.
    
    This is the main calculation function. It validates inputs and calls
    the optimized JIT-compiled core functions.
    
    Args:
        data: Input price data (1D array-like, typically closing prices)
        length: Period for smoothing factor calculation (default: 9)
    
    Returns:
        Tuple of (itrend, trigger) numpy arrays
    
    Raises:
        ValueError: If length < 1 or data is empty
    
    Example:
        >>> import numpy as np
        >>> prices = np.random.randn(1000).cumsum() + 100
        >>> itrend, trigger = calculate_itrend(prices, length=9)
    """
    if length < 1:
        raise ValueError("Length must be >= 1")
    
    data = np.asarray(data, dtype=np.float64)
    
    if len(data) == 0:
        return np.array([]), np.array([])
    
    alpha = 2.0 / (length + 1)
    
    itrend = _itrend_core(data, alpha)
    trigger = _trigger_line(itrend)
    
    itrend[:6] = np.nan
    trigger[:8] = np.nan
    
    return itrend, trigger


def calculate_itrend_series(series: pd.Series, length: int = 9) -> Tuple[pd.Series, pd.Series]:
    """
    Calculate ITrend and Trigger from a pandas Series.
    
    Convenience wrapper that maintains pandas index alignment.
    
    Args:
        series: Input price series (typically df['close'])
        length: Period for smoothing factor calculation (default: 9)
    
    Returns:
        Tuple of (itrend_series, trigger_series) with original index
    
    Example:
        >>> itrend, trigger = calculate_itrend_series(df['close'], length=9)
    """
    itrend_arr, trigger_arr = calculate_itrend(series.values, length)
    
    itrend_series = pd.Series(itrend_arr, index=series.index, name='itrend')
    trigger_series = pd.Series(trigger_arr, index=series.index, name='trigger')
    
    return itrend_series, trigger_series


def itrend_indicator(dataframe: pd.DataFrame, 
                     period: int = 9, 
                     column: str = 'close',
                     prefix: str = '') -> pd.DataFrame:
    """
    Add ITrend indicator columns to a Freqtrade dataframe.
    
    This is the primary function for Freqtrade strategy integration.
    It adds 'itrend' and 'trigger' columns to the dataframe.
    
    Args:
        dataframe: Freqtrade OHLCV dataframe
        period: ITrend period/length (default: 9)
        column: Price column to use (default: 'close')
        prefix: Optional prefix for column names (e.g., 'fast_' for 'fast_itrend')
    
    Returns:
        DataFrame with added itrend and trigger columns
    
    Example in Freqtrade strategy:
        def populate_indicators(self, dataframe, metadata):
            dataframe = itrend_indicator(dataframe, period=9)
            # Now you can use dataframe['itrend'] and dataframe['trigger']
            return dataframe
    
    Example with multiple periods:
        def populate_indicators(self, dataframe, metadata):
            dataframe = itrend_indicator(dataframe, period=9, prefix='fast_')
            dataframe = itrend_indicator(dataframe, period=21, prefix='slow_')
            # Use dataframe['fast_itrend'], dataframe['slow_itrend'], etc.
            return dataframe
    """
    itrend, trigger = calculate_itrend(dataframe[column].values, period)
    
    itrend_col = f'{prefix}itrend' if prefix else 'itrend'
    trigger_col = f'{prefix}trigger' if prefix else 'trigger'
    
    dataframe[itrend_col] = itrend
    dataframe[trigger_col] = trigger
    
    return dataframe
