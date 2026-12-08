"""
Predicted RSI with Hampel Outlier Detection
============================================
Calculates RSI using predicted future close prices and detects
peak signals using Hampel filter for outlier detection.

Usage:
    from indicators.dynamic_stoploss import calculate_predicted_rsi_signals
    
    # In populate_indicators (after FreqAI predictions):
    dataframe = calculate_predicted_rsi_signals(
        dataframe,
        label_period=24,
        rsi_period=14,
        hampel_window=7,
        hampel_threshold=3.0
    )
"""

import pandas as pd
import numpy as np
import talib

from indicators.robust_stats import hampel_identifier


def hampel_filter(series: pd.Series, window: int = 7, threshold: float = 3.0) -> pd.Series:
    """Backward-compatible adapter to the canonical RobustMAD Hampel identifier."""
    return hampel_identifier(series, window_size=window, n_sigmas=threshold)


def detect_rsi_peaks(
    rsi: pd.Series,
    hampel_window: int = 7,
    hampel_threshold: float = 3.0,
    overbought: float = 70.0,
    oversold: float = 30.0
) -> tuple:
    """
    Detect RSI peaks using Hampel outlier filter.
    
    Args:
        rsi: RSI series
        hampel_window: Window for Hampel filter
        hampel_threshold: Threshold for outlier detection
        overbought: RSI level considered overbought
        oversold: RSI level considered oversold
        
    Returns:
        tuple: (upper_peaks, lower_peaks) boolean series
    """
    is_outlier = hampel_filter(rsi, window=hampel_window, threshold=hampel_threshold)
    
    upper_peaks = is_outlier & (rsi > overbought)
    lower_peaks = is_outlier & (rsi < oversold)
    
    return upper_peaks, lower_peaks


def calculate_predicted_rsi_signals(
    dataframe: pd.DataFrame,
    label_period: int = 24,
    rsi_period: int = 14,
    hampel_window: int = 7,
    hampel_threshold: float = 3.0,
    overbought: float = 70.0,
    oversold: float = 30.0
) -> pd.DataFrame:
    """
    Calculate RSI from predicted close prices and detect peak signals.
    
    This function:
    1. Constructs a virtual dataframe with predicted closes appended
    2. Calculates RSI on the extended price series
    3. Uses Hampel filter to detect RSI outliers (peaks)
    4. Shifts signals back to align with current candle
    
    IMPORTANT: Only uses predictions where do_predict == 1 to prevent data leakage.
    When model predictions are unavailable, signals are disabled (False).
    
    The result shows where predicted RSI would hit extreme levels,
    allowing early entry/exit before the actual peak occurs.
    
    Args:
        dataframe: Dataframe with FreqAI predicted close columns (&-close_1, &-close_2, etc.)
                   and 'do_predict' column indicating valid predictions
        label_period: Number of future candles predicted
        rsi_period: RSI calculation period
        hampel_window: Hampel filter window size
        hampel_threshold: Hampel outlier threshold (MAD multiplier)
        overbought: RSI level for upper peak detection
        oversold: RSI level for lower peak detection
        
    Returns:
        dataframe: With added columns:
            - predicted_rsi: RSI calculated from predicted prices (NaN where invalid)
            - predicted_rsi_upper_peak: Boolean, True at predicted overbought outliers
            - predicted_rsi_lower_peak: Boolean, True at predicted oversold outliers
            - buy_signal: Boolean, True when lower peak detected (buy opportunity)
            - sell_signal: Boolean, True when upper peak detected (sell opportunity)
    """
    df = dataframe.copy()
    n_rows = len(df)
    
    predicted_close_cols = [f"&-close_{i}" for i in range(1, label_period + 1)]
    available_cols = [col for col in predicted_close_cols if col in df.columns]
    
    df["predicted_rsi"] = np.nan
    df["predicted_rsi_upper_peak"] = False
    df["predicted_rsi_lower_peak"] = False
    df["buy_signal"] = False
    df["sell_signal"] = False
    
    if not available_cols:
        return df
    
    has_do_predict = "do_predict" in df.columns
    
    all_rsi_extended = []
    valid_prediction = []
    
    for idx in range(n_rows):
        is_valid = True
        if has_do_predict:
            is_valid = df["do_predict"].iloc[idx] == 1
        
        valid_prediction.append(is_valid)
        
        if not is_valid:
            all_rsi_extended.append(np.nan)
            continue
        
        historical_prices = df["close"].iloc[max(0, idx - rsi_period * 2):idx + 1].values
        
        predicted_prices = df[available_cols].iloc[idx].values
        predicted_prices = predicted_prices[~np.isnan(predicted_prices)]
        
        if len(predicted_prices) == 0:
            all_rsi_extended.append(np.nan)
            continue
        
        extended_prices = np.concatenate([historical_prices, predicted_prices])
        
        if len(extended_prices) >= rsi_period + 1:
            rsi_values = talib.RSI(extended_prices.astype(float), timeperiod=rsi_period)
            last_predicted_rsi = rsi_values[-1] if len(rsi_values) > 0 else np.nan
        else:
            last_predicted_rsi = np.nan
        
        all_rsi_extended.append(last_predicted_rsi)
    
    df["predicted_rsi"] = all_rsi_extended
    
    upper_peaks, lower_peaks = detect_rsi_peaks(
        df["predicted_rsi"],
        hampel_window=hampel_window,
        hampel_threshold=hampel_threshold,
        overbought=overbought,
        oversold=oversold
    )
    
    df["predicted_rsi_upper_peak"] = upper_peaks
    df["predicted_rsi_lower_peak"] = lower_peaks
    
    valid_mask = pd.Series(valid_prediction, index=df.index)
    df["buy_signal"] = lower_peaks & valid_mask
    df["sell_signal"] = upper_peaks & valid_mask
    
    return df
