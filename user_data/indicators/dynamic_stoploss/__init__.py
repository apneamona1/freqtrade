"""
Dynamic Stoploss - Custom Indicators Package
=============================================
ATR-based dynamic stoploss indicators for trading strategies.

Usage in strategy:
    from indicators.dynamic_stoploss import custom_stoploss

Each strategy app should have its own subfolder here to avoid conflicts:
    indicators/dynamic_stoploss/    <- Stoploss indicators
    indicators/another_strategy/    <- Another strategy
    indicators/my_scalper/          <- Yet another
"""

from .stoploss import custom_stoploss
from .predicted_rsi import calculate_predicted_rsi_signals, hampel_filter, detect_rsi_peaks

__all__ = ['custom_stoploss', 'calculate_predicted_rsi_signals', 'hampel_filter', 'detect_rsi_peaks']
