"""
Freqtrade Helper Functions

Convenience functions for integrating robust-stats with Freqtrade strategies.
"""

import pandas as pd
from typing import Optional
from .estimators import mad_estimator, sn_estimator, qn_estimator, hampel_identifier


def detect_price_outliers(dataframe: pd.DataFrame, 
                          window: int = 21,
                          n_sigmas: float = 3.0,
                          scale_estimator: str = 'qn') -> pd.DataFrame:
    """
    Detect price outliers in Freqtrade DataFrame.
    
    Parameters:
    -----------
    dataframe : pd.DataFrame
        Freqtrade DataFrame with OHLCV data
    window : int
        Moving window size (default: 21)
    n_sigmas : float
        Number of standard deviations for threshold (default: 3.0)
    scale_estimator : str
        Scale estimator to use: 'mad', 'sn', or 'qn' (default: 'qn')
    
    Returns:
    --------
    pd.DataFrame
        Original DataFrame with added columns:
        - 'price_outlier': Boolean mask of price outliers
        - 'close_clean': Cleaned close prices (outliers = NaN)
    """
    df = dataframe.copy()
    
    df['price_outlier'] = hampel_identifier(
        df['close'],
        window_size=window,
        scale_estimator=scale_estimator,
        n_sigmas=n_sigmas,
        return_outliers=True
    )
    
    df['close_clean'] = hampel_identifier(
        df['close'],
        window_size=window,
        scale_estimator=scale_estimator,
        n_sigmas=n_sigmas,
        return_outliers=False
    )
    
    return df


def detect_volume_outliers(dataframe: pd.DataFrame,
                           window: int = 21,
                           n_sigmas: float = 3.5,
                           scale_estimator: str = 'mad') -> pd.DataFrame:
    """
    Detect volume outliers (wash trading, exchange issues) in Freqtrade DataFrame.
    
    Parameters:
    -----------
    dataframe : pd.DataFrame
        Freqtrade DataFrame with OHLCV data
    window : int
        Moving window size (default: 21)
    n_sigmas : float
        Number of standard deviations for threshold (default: 3.5)
    scale_estimator : str
        Scale estimator: 'mad' (default, fastest), 'sn', or 'qn'
    
    Returns:
    --------
    pd.DataFrame
        Original DataFrame with added columns:
        - 'volume_outlier': Boolean mask of volume outliers
        - 'volume_clean': Cleaned volume (outliers = NaN)
    """
    df = dataframe.copy()
    
    df['volume_outlier'] = hampel_identifier(
        df['volume'],
        window_size=window,
        scale_estimator=scale_estimator,
        n_sigmas=n_sigmas,
        return_outliers=True
    )
    
    df['volume_clean'] = hampel_identifier(
        df['volume'],
        window_size=window,
        scale_estimator=scale_estimator,
        n_sigmas=n_sigmas,
        return_outliers=False
    )
    
    return df


def add_robust_volatility(dataframe: pd.DataFrame,
                          window: int = 21,
                          estimator: str = 'qn') -> pd.DataFrame:
    """
    Add robust volatility measure to Freqtrade DataFrame.
    
    Parameters:
    -----------
    dataframe : pd.DataFrame
        Freqtrade DataFrame with OHLCV data
    window : int
        Rolling window size (default: 21)
    estimator : str
        Which estimator to use: 'mad', 'sn', or 'qn' (default: 'qn')
    
    Returns:
    --------
    pd.DataFrame
        Original DataFrame with added column 'volatility_robust'
    """
    df = dataframe.copy()
    
    if estimator == 'mad':
        func = mad_estimator
    elif estimator == 'sn':
        func = sn_estimator
    else:
        func = qn_estimator
    
    df['volatility_robust'] = df['close'].rolling(window).apply(
        lambda x: func(x) if len(x) >= 3 else 0,
        raw=False
    )
    
    return df


def prepare_clean_dataframe(dataframe: pd.DataFrame,
                            price_window: int = 21,
                            volume_window: int = 21,
                            volatility_window: int = 21) -> pd.DataFrame:
    """
    Prepare a cleaned Freqtrade DataFrame with all robust statistics.
    
    This is a convenience function that applies all common transformations:
    - Price outlier detection and cleaning
    - Volume outlier detection and cleaning  
    - Robust volatility calculation
    
    Parameters:
    -----------
    dataframe : pd.DataFrame
        Freqtrade DataFrame with OHLCV data
    price_window : int
        Window for price outlier detection (default: 21)
    volume_window : int
        Window for volume outlier detection (default: 21)
    volatility_window : int
        Window for volatility calculation (default: 21)
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with added columns:
        - price_outlier, close_clean
        - volume_outlier, volume_clean
        - volatility_robust
    """
    df = dataframe.copy()
    
    df = detect_price_outliers(df, window=price_window)
    df = detect_volume_outliers(df, window=volume_window)
    df = add_robust_volatility(df, window=volatility_window)
    
    return df
