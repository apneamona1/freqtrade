"""
AG_ExampleStrategy - FreqAI AutoGluon Example Strategy

App: freqai_autogluon
Prefix: AG_

This strategy demonstrates how to use the AutoGluon integration
with FreqAI for automated machine learning-based trading.

Usage:
    freqtrade backtesting \
        --config user_data/configs/freqai_autogluon/config_regressor.example.json \
        --strategy AG_ExampleStrategy \
        --freqaimodel AutoGluonRegressor
"""

import logging
from functools import reduce
import pandas as pd
import numpy as np
import talib.abstract as ta
from pandas import DataFrame
from freqtrade.strategy import IStrategy
from technical import qtpylib

logger = logging.getLogger(__name__)


class AG_ExampleStrategy(IStrategy):
    """
    Example strategy using AutoGluonRegressor for price prediction.
    
    Features:
    - Technical indicator features using feature_engineering methods
    - Prediction targets using set_freqai_targets()
    - FreqAI predictions in populate_entry/exit_trend()
    - Time series feature engineering with tsfresh, tsflex, tsfel
    """
    
    # Strategy metadata
    INTERFACE_VERSION = 3
    
    minimal_roi = {"0": 0.1, "240": -1}
    
    plot_config = {
        "main_plot": {},
        "subplots": {
            "prediction": {"prediction": {"color": "blue"}},
            "do_predict": {"do_predict": {"color": "brown"}},
            "DI_values": {"DI_values": {"color": "grey"}},
            "target": {"target": {"color": "brown"}},
        },
    }
    
    process_only_new_candles = True
    stoploss = -0.05
    use_exit_signal = True
    startup_candle_count: int = 300
    can_short = True
    
    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int,
                                       metadata: dict, **kwargs) -> DataFrame:
        """
        Create features from all indicators using different periods.
        Features must be prefixed with '%' to be recognized by FreqAI.
        """
        dataframe["%-rsi-period"] = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-mfi-period"] = ta.MFI(dataframe, timeperiod=period)
        dataframe["%-adx-period"] = ta.ADX(dataframe, timeperiod=period)
        dataframe["%-cci-period"] = ta.CCI(dataframe, timeperiod=period)
        dataframe["%-willr-period"] = ta.WILLR(dataframe, timeperiod=period)
        
        bollinger = qtpylib.bollinger_bands(
            qtpylib.typical_price(dataframe), window=period, stds=2.2
        )
        dataframe["%-bb_lowerband-period"] = bollinger["lower"]
        dataframe["%-bb_middleband-period"] = bollinger["mid"]
        dataframe["%-bb_upperband-period"] = bollinger["upper"]
        
        dataframe["%-bb_width-period"] = (
            dataframe["%-bb_upperband-period"]
            - dataframe["%-bb_lowerband-period"]
        ) / dataframe["%-bb_middleband-period"]
        
        dataframe["%-close-bb_lower-period"] = (
            dataframe["close"] / dataframe["%-bb_lowerband-period"]
        )
        
        dataframe["%-ema-period"] = ta.EMA(dataframe, timeperiod=period)
        dataframe["%-sma-period"] = ta.SMA(dataframe, timeperiod=period)
        dataframe["%-tema-period"] = ta.TEMA(dataframe, timeperiod=period)
        
        return dataframe
    
    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """Create basic features that don't require periods."""
        dataframe["%-pct-change"] = dataframe["close"].pct_change()
        dataframe["%-raw_volume"] = dataframe["volume"]
        dataframe["%-raw_price"] = dataframe["close"]
        
        return dataframe
    
    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Create standard features including advanced time series features.
        Uses tsfresh, tsflex, and tsfel libraries for automated feature extraction.
        """
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek
        dataframe["%-hour_of_day"] = dataframe["date"].dt.hour
        
        # TSFLEX - Fast multi-window features
        try:
            from tsflex.features import FeatureCollection, MultipleFeatureDescriptors
            
            fc = FeatureCollection(
                MultipleFeatureDescriptors(
                    functions=[np.mean, np.std, np.min, np.max],
                    series_names=["close", "volume"],
                    windows=[10, 20, 50],
                    strides=1
                )
            )
            
            features_df = fc.calculate(
                dataframe[['close', 'volume']], 
                return_df=True,
                approve_sparsity=True
            )
            
            for col in features_df.columns:
                dataframe[f"%-tsflex_{col}"] = features_df[col].values
                
        except Exception as e:
            logger.warning(f"TSFLEX feature extraction failed: {e}")
        
        return dataframe
    
    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """Define prediction targets for the model."""
        dataframe["&-s_close"] = (
            dataframe["close"]
            .shift(-self.freqai_info["feature_parameters"]["label_period_candles"])
            .rolling(self.freqai_info["feature_parameters"]["label_period_candles"])
            .mean()
            / dataframe["close"]
            - 1
        )
        
        return dataframe
    
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Add indicators and FreqAI predictions to dataframe."""
        dataframe = self.freqai.start(dataframe, metadata, self)
        return dataframe
    
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Define entry conditions based on predictions."""
        enter_long_conditions = [
            dataframe["do_predict"] == 1,
            dataframe["&-s_close"] > 0.01,
        ]

        if enter_long_conditions:
            dataframe.loc[
                reduce(lambda x, y: x & y, enter_long_conditions), "enter_long"
            ] = 1

        enter_short_conditions = [
            dataframe["do_predict"] == 1,
            dataframe["&-s_close"] < -0.01,
        ]

        if enter_short_conditions:
            dataframe.loc[
                reduce(lambda x, y: x & y, enter_short_conditions), "enter_short"
            ] = 1

        return dataframe
    
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Define exit conditions."""
        exit_long_conditions = [
            dataframe["do_predict"] == 1,
            dataframe["&-s_close"] < 0,
        ]

        if exit_long_conditions:
            dataframe.loc[
                reduce(lambda x, y: x & y, exit_long_conditions), "exit_long"
            ] = 1

        exit_short_conditions = [
            dataframe["do_predict"] == 1,
            dataframe["&-s_close"] > 0,
        ]

        if exit_short_conditions:
            dataframe.loc[
                reduce(lambda x, y: x & y, exit_short_conditions), "exit_short"
            ] = 1

        return dataframe
