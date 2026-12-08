"""
ITrend Strategy
===============
Example Freqtrade strategy using Ehler's Instantaneous Trendline indicator.

This demonstrates how to integrate the ITrend indicator into a Freqtrade strategy.
Customize the entry/exit logic according to your trading preferences.

Usage:
    freqtrade trade --strategy ITrendStrategy
"""

from freqtrade.strategy import IStrategy, IntParameter
from pandas import DataFrame

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from indicators.itrend import itrend_indicator


class ITrendStrategy(IStrategy):
    """
    Example strategy using Ehler's Instantaneous Trendline (ITrend) indicator.
    
    Entry Signal: ITrend crosses above Trigger (bullish crossover)
    Exit Signal: ITrend crosses below Trigger (bearish crossover)
    
    This is an example strategy for demonstration purposes.
    Backtest thoroughly before using with real funds.
    """
    
    INTERFACE_VERSION = 3
    
    timeframe = '1h'
    
    can_short = False
    
    minimal_roi = {
        "0": 0.1,
        "30": 0.05,
        "60": 0.02,
        "120": 0
    }
    
    stoploss = -0.10
    
    trailing_stop = True
    trailing_stop_positive = 0.01
    trailing_stop_positive_offset = 0.02
    trailing_only_offset_is_reached = True
    
    itrend_period = IntParameter(5, 30, default=9, space='buy', optimize=True)
    
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Add ITrend indicator to the dataframe.
        """
        dataframe = itrend_indicator(
            dataframe, 
            period=self.itrend_period.value, 
            column='close'
        )
        
        dataframe['itrend_above_trigger'] = dataframe['itrend'] > dataframe['trigger']
        
        return dataframe
    
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Entry signal: ITrend crosses above Trigger line (bullish crossover).
        """
        dataframe.loc[
            (
                (dataframe['itrend'] > dataframe['trigger']) &
                (dataframe['itrend'].shift(1) <= dataframe['trigger'].shift(1)) &
                (dataframe['volume'] > 0)
            ),
            'enter_long'
        ] = 1
        
        return dataframe
    
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Exit signal: ITrend crosses below Trigger line (bearish crossover).
        """
        dataframe.loc[
            (
                (dataframe['itrend'] < dataframe['trigger']) &
                (dataframe['itrend'].shift(1) >= dataframe['trigger'].shift(1)) &
                (dataframe['volume'] > 0)
            ),
            'exit_long'
        ] = 1
        
        return dataframe
