"""
Ehler's Instantaneous Trendline (ITrend) Indicator
===================================================
High-performance implementation for Freqtrade integration.

Usage in Freqtrade strategy:
    from freqtrade_custom.indicators.itrend import itrend_indicator
    
    def populate_indicators(self, dataframe, metadata):
        dataframe = itrend_indicator(dataframe, period=9, column='close')
        return dataframe
"""

from freqtrade_custom.indicators.itrend.indicator import (
    calculate_itrend,
    calculate_itrend_series,
    itrend_indicator
)

__all__ = ['calculate_itrend', 'calculate_itrend_series', 'itrend_indicator']
