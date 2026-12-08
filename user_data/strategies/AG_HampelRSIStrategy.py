"""
Hampel Identifier RSI Strategy - Advanced Outlier Detection

This strategy demonstrates using Hampel Identifier on a modified RSI:
1. Shift close prices
2. Append prediction to create "future-aware" series
3. Calculate RSI on modified series
4. Apply Hampel Identifier to detect outliers
5. Shift back for strategy use

Author: FreqAI-AutoGluon Integration Team
"""

import logging
import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame
from freqtrade.strategy import IStrategy

logger = logging.getLogger(__name__)


class AG_HampelRSIStrategy(IStrategy):
    """
    Strategy using Hampel Identifier on prediction-enhanced RSI.
    
    The Hampel Identifier detects outliers in the RSI signal by:
    - Using median instead of mean (robust to outliers)
    - Computing Median Absolute Deviation (MAD)
    - Flagging points that deviate significantly from local median
    
    This can identify:
    - Extreme overbought/oversold conditions
    - Unusual market behavior
    - Potential reversal points
    """
    
    # Strategy metadata
    INTERFACE_VERSION = 3
    can_short = True
    
    # Minimal ROI
    minimal_roi = {
        "0": 0.05,
        "30": 0.03,
        "60": 0.01
    }
    
    # Stoploss
    stoploss = -0.05
    
    # Timeframe
    timeframe = '5m'
    
    # Startup candles
    startup_candle_count = 100
    
    # Hampel filter parameters
    hampel_window = 21  # Window size for Hampel filter
    hampel_threshold = 3.0  # Number of standard deviations
    
    # RSI parameters
    rsi_period = 14
    prediction_shift = 5  # How many candles forward to append prediction
    
    def hampel_filter(self, data: pd.Series, window_size: int = 21, n_sigma: float = 3.0) -> dict:
        """
        Apply Hampel filter for outlier detection.
        
        Parameters
        ----------
        data : pd.Series
            Input time series
        window_size : int
            Size of sliding window (default: 21)
        n_sigma : float
            Threshold in standard deviations (default: 3.0)
        
        Returns
        -------
        dict
            Dictionary containing:
            - filtered_data: Series with outliers replaced by median
            - outlier_mask: Boolean mask of outliers
            - median: Rolling median
            - mad: Median Absolute Deviation
        """
        try:
            from hampel import hampel
            
            # Apply hampel filter
            result = hampel(data, window_size=window_size, n_sigma=n_sigma)
            
            return {
                'filtered_data': result.filtered_data,
                'outlier_mask': pd.Series(False, index=data.index).values,  # Will be True at outlier_indices
                'median': result.medians,
                'mad': result.median_absolute_deviations,
                'outlier_indices': result.outlier_indices
            }
            
        except ImportError:
            logger.warning("hampel package not installed, using custom implementation")
            return self._hampel_custom(data, window_size, n_sigma)
    
    def _hampel_custom(self, data: pd.Series, window_size: int = 21, n_sigma: float = 3.0) -> dict:
        """
        Custom Hampel filter implementation using pandas rolling.
        
        Faster than loop-based approaches, works without external package.
        """
        L = 1.4826  # Scale factor for Gaussian distribution
        
        # Calculate rolling median
        rolling_median = data.rolling(window=window_size, center=True).median()
        
        # Calculate difference from median
        difference = np.abs(data - rolling_median)
        
        # Calculate MAD (Median Absolute Deviation)
        mad = difference.rolling(window=window_size, center=True).median()
        
        # Calculate threshold
        threshold = n_sigma * L * mad
        
        # Identify outliers
        outlier_mask = difference > threshold
        
        # Create filtered data (replace outliers with median)
        filtered_data = data.copy()
        filtered_data[outlier_mask] = rolling_median[outlier_mask]
        
        return {
            'filtered_data': filtered_data,
            'outlier_mask': outlier_mask,
            'median': rolling_median,
            'mad': mad,
            'outlier_indices': np.where(outlier_mask)[0]
        }
    
    def create_prediction_enhanced_rsi(self, dataframe: DataFrame, prediction_col: str = '&-s_close') -> DataFrame:
        """
        Create RSI indicator enhanced with prediction data.
        
        Process:
        1. Take close prices
        2. Append prediction value(s) to simulate future
        3. Calculate RSI on this extended series
        4. Apply Hampel Identifier
        5. Map results back to original dataframe
        
        Parameters
        ----------
        dataframe : DataFrame
            Strategy dataframe with predictions
        prediction_col : str
            Name of prediction column (default: '&-s_close')
        
        Returns
        -------
        DataFrame
            Dataframe with Hampel-filtered RSI columns
        """
        # Check if predictions are available
        if prediction_col not in dataframe.columns:
            logger.warning(f"Prediction column {prediction_col} not found, using standard RSI")
            dataframe['rsi_hampel'] = ta.RSI(dataframe, timeperiod=self.rsi_period)
            dataframe['rsi_is_outlier'] = False
            return dataframe
        
        # Create extended price series with prediction
        close_prices = dataframe['close'].copy()
        predictions = dataframe[prediction_col].copy()
        
        # For each row, create a "future-aware" series
        rsi_hampel_values = []
        outlier_flags = []
        
        for i in range(len(dataframe)):
            # Get historical prices up to current point
            historical = close_prices.iloc[:i+1].values
            
            # Get prediction and convert to price
            if pd.notna(predictions.iloc[i]):
                # Prediction might be percentage change or absolute price
                # Assuming it's percentage change: convert to price
                pred_value = close_prices.iloc[i] * (1 + predictions.iloc[i] / 100)
                
                # Create extended series: historical + prediction(s)
                extended = np.append(historical, [pred_value] * self.prediction_shift)
            else:
                extended = historical
            
            # Calculate RSI on extended series
            if len(extended) >= self.rsi_period + 1:
                rsi_extended = ta.RSI(pd.Series(extended), timeperiod=self.rsi_period)
                # Take the current RSI value (before predictions)
                rsi_current = rsi_extended.iloc[len(historical) - 1]
            else:
                rsi_current = np.nan
            
            rsi_hampel_values.append(rsi_current)
            outlier_flags.append(False)  # Will update after Hampel filter
        
        # Convert to Series
        rsi_series = pd.Series(rsi_hampel_values, index=dataframe.index)
        
        # Apply Hampel Identifier to detect outliers in RSI
        hampel_result = self.hampel_filter(
            rsi_series, 
            window_size=self.hampel_window,
            n_sigma=self.hampel_threshold
        )
        
        # Add to dataframe
        dataframe['rsi_prediction_enhanced'] = rsi_series
        dataframe['rsi_hampel_filtered'] = hampel_result['filtered_data']
        dataframe['rsi_hampel_median'] = hampel_result['median']
        dataframe['rsi_is_outlier'] = False
        
        # Mark outliers
        for idx in hampel_result['outlier_indices']:
            if idx < len(dataframe):
                dataframe.iloc[idx, dataframe.columns.get_loc('rsi_is_outlier')] = True
        
        # Add outlier score (distance from median in MAD units)
        dataframe['rsi_outlier_score'] = np.abs(
            rsi_series - hampel_result['median']
        ) / (hampel_result['mad'] + 1e-10)
        
        return dataframe
    
    # ========================================================================
    # FreqAI Feature Engineering Methods
    # ========================================================================
    
    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int, metadata: dict, **kwargs) -> DataFrame:
        """Create features for AutoGluon training."""
        # Basic indicators
        dataframe[f'%-rsi-{period}'] = ta.RSI(dataframe, timeperiod=period)
        dataframe[f'%-mfi-{period}'] = ta.MFI(dataframe, timeperiod=period)
        dataframe[f'%-adx-{period}'] = ta.ADX(dataframe, timeperiod=period)
        
        # Bollinger Bands
        bollinger = ta.BBANDS(dataframe, timeperiod=period)
        dataframe[f'%-bb_upper-{period}'] = bollinger['upperband']
        dataframe[f'%-bb_middle-{period}'] = bollinger['middleband']
        dataframe[f'%-bb_lower-{period}'] = bollinger['lowerband']
        
        return dataframe
    
    def feature_engineering_expand_basic(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """Create basic features."""
        dataframe['%-pct_change'] = dataframe['close'].pct_change()
        dataframe['%-volume'] = dataframe['volume']
        
        return dataframe
    
    def feature_engineering_standard(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """Create standard features."""
        dataframe['%-day_of_week'] = dataframe['date'].dt.dayofweek
        dataframe['%-hour_of_day'] = dataframe['date'].dt.hour
        
        return dataframe
    
    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """
        Define prediction target: future price change.
        """
        dataframe['&-s_close'] = (
            dataframe['close']
            .shift(-self.freqai_info['feature_parameters']['label_period_candles'])
            .rolling(self.freqai_info['feature_parameters']['label_period_candles'])
            .mean()
            / dataframe['close']
            - 1
        ) * 100  # Percentage change
        
        return dataframe
    
    # ========================================================================
    # Strategy Indicators and Signals
    # ========================================================================
    
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Add indicators to strategy dataframe.
        
        This is where the magic happens:
        1. FreqAI predictions are populated
        2. Hampel-enhanced RSI is calculated
        3. Outliers are detected
        """
        # Get FreqAI predictions
        dataframe = self.freqai.start(dataframe, metadata, self)
        
        # Create prediction-enhanced RSI with Hampel filter
        dataframe = self.create_prediction_enhanced_rsi(dataframe)
        
        # Standard RSI for comparison
        dataframe['rsi_standard'] = ta.RSI(dataframe, timeperiod=self.rsi_period)
        
        # Additional indicators
        dataframe['ema_50'] = ta.EMA(dataframe, timeperiod=50)
        dataframe['ema_200'] = ta.EMA(dataframe, timeperiod=200)
        
        return dataframe
    
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Entry signals based on Hampel-filtered RSI.
        
        Strategy:
        - Enter long when RSI shows outlier oversold condition
        - Require prediction to be positive
        - Require price above EMA 50
        """
        conditions_long = [
            dataframe['do_predict'] == 1,  # Trust prediction
            dataframe['rsi_is_outlier'] == True,  # RSI is an outlier
            dataframe['rsi_prediction_enhanced'] < 30,  # Oversold
            dataframe['rsi_outlier_score'] > 2.5,  # Strong outlier signal
            dataframe['&-s_close'] > 0,  # Positive prediction
            dataframe['close'] > dataframe['ema_50'],  # Uptrend
        ]
        
        if conditions_long:
            dataframe.loc[
                reduce(lambda x, y: x & y, conditions_long),
                'enter_long'
            ] = 1
        
        # Short conditions
        conditions_short = [
            dataframe['do_predict'] == 1,
            dataframe['rsi_is_outlier'] == True,
            dataframe['rsi_prediction_enhanced'] > 70,  # Overbought
            dataframe['rsi_outlier_score'] > 2.5,
            dataframe['&-s_close'] < 0,  # Negative prediction
            dataframe['close'] < dataframe['ema_50'],  # Downtrend
        ]
        
        if conditions_short:
            dataframe.loc[
                reduce(lambda x, y: x & y, conditions_short),
                'enter_short'
            ] = 1
        
        return dataframe
    
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Exit signals: when RSI returns to normal range.
        """
        # Exit long when RSI normalizes or becomes overbought
        conditions_exit_long = [
            (dataframe['rsi_prediction_enhanced'] > 50) |
            (dataframe['rsi_is_outlier'] == False)
        ]
        
        if conditions_exit_long:
            dataframe.loc[
                reduce(lambda x, y: x & y, conditions_exit_long),
                'exit_long'
            ] = 1
        
        # Exit short when RSI normalizes or becomes oversold
        conditions_exit_short = [
            (dataframe['rsi_prediction_enhanced'] < 50) |
            (dataframe['rsi_is_outlier'] == False)
        ]
        
        if conditions_exit_short:
            dataframe.loc[
                reduce(lambda x, y: x & y, conditions_exit_short),
                'exit_short'
            ] = 1
        
        return dataframe


# Helper function for reduce
from functools import reduce
