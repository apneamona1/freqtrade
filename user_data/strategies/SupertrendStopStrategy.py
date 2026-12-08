"""
Example Freqtrade Strategy using Custom Supertrend Indicators
This is a template showing how to integrate the custom indicators
"""
from freqtrade.strategy import IStrategy, IntParameter, DecimalParameter
from pandas import DataFrame
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from indicators.supertrend_roi import custom_stoploss, custom_buy_price, supertrend_bands


class SupertrendStopStrategy(IStrategy):
    """
    Example strategy demonstrating custom Supertrend-based indicators:
    - Trailing stoploss that ratchets up
    - Buy price hunting that ratchets down
    """
    
    INTERFACE_VERSION = 3
    
    timeframe = '5m'
    
    can_short = False
    
    minimal_roi = {
        "0": 0.05,
        "30": 0.025,
        "60": 0.01,
        "120": 0
    }
    
    stoploss = -0.10
    
    trailing_stop = False
    use_custom_stoploss = True
    
    st_period = IntParameter(5, 20, default=10, space="buy", optimize=True)
    st_multiplier = DecimalParameter(1.0, 5.0, default=3.0, space="buy", optimize=True)
    buy_multiplier = DecimalParameter(1.0, 4.0, default=2.0, space="buy", optimize=True)
    hardstop_pct = DecimalParameter(-0.10, -0.02, default=-0.06, space="sell", optimize=True)
    
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Add custom Supertrend-based indicators"""
        
        period = self.st_period.value
        multiplier = self.st_multiplier.value
        buy_mult = self.buy_multiplier.value
        hardstop = self.hardstop_pct.value
        
        stoploss_df = custom_stoploss(
            dataframe, 
            period=period, 
            multiplier=multiplier,
            hardstop=hardstop
        )
        dataframe['trailing_stop'] = stoploss_df['stoploss']
        
        buy_df = custom_buy_price(
            dataframe, 
            period=period, 
            multiplier=buy_mult
        )
        dataframe['buy_target'] = buy_df['buy_price']
        
        bands = supertrend_bands(dataframe, period=period, multiplier=multiplier)
        dataframe['st_upper'] = bands['upper_band']
        dataframe['st_lower'] = bands['lower_band']
        
        dataframe['trend'] = np.where(
            dataframe['close'] > dataframe['st_lower'],
            1,
            -1
        )
        
        dataframe['buy_signal'] = (
            (dataframe['low'] <= dataframe['buy_target']) &
            (dataframe['trend'] == 1)
        ).astype(int)
        
        return dataframe
    
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Define entry conditions"""
        
        dataframe.loc[
            (
                (dataframe['trend'] == 1) &
                (dataframe['trend'].shift(1) == -1)
            ),
            'enter_long'
        ] = 1
        
        return dataframe
    
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Define exit conditions"""
        
        dataframe.loc[
            (
                (dataframe['close'] < dataframe['trailing_stop'])
            ),
            'exit_long'
        ] = 1
        
        return dataframe
    
    def custom_stoploss(self, pair: str, trade, current_time, current_rate, 
                        current_profit, **kwargs) -> float:
        """
        Custom stoploss using the trailing_stop indicator
        Returns the stoploss as a ratio (negative number)
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        
        if len(dataframe) == 0:
            return self.stoploss
        
        last_candle = dataframe.iloc[-1]
        trailing_stop_price = last_candle['trailing_stop']
        
        if trailing_stop_price > 0:
            stoploss_ratio = (trailing_stop_price / current_rate) - 1
            return max(stoploss_ratio, self.stoploss)
        
        return self.stoploss
