"""
Advanced FreqAI Strategy with AutoGluon Integration

This strategy demonstrates:
- Multi-timeframe feature engineering
- Multi-label predictions (multiple time horizons)
- Classification and regression combined
- Cloud training support
- Advanced entry/exit logic using ML predictions

Author: FreqAI-AutoGluon Integration Team
License: MIT
"""

import logging
from functools import reduce
import pandas as pd
import numpy as np
from pandas import DataFrame
from freqtrade.strategy import IStrategy, DecimalParameter, IntParameter
import talib.abstract as ta

logger = logging.getLogger(__name__)


class AG_AdvancedStrategy(IStrategy):
    """
    Advanced strategy using AutoGluon for multi-label predictions.
    
    Features:
    - Multi-timeframe analysis (5m, 15m, 1h, 4h)
    - Technical indicators across timeframes
    - Multi-label predictions: 1h, 4h, 24h price changes
    - Direction classification for risk management
    - Confidence-based position sizing
    
    Compatible Models:
    - AutoGluonRegressor: Single target regression
    - AutoGluonClassifier: Direction prediction
    - AutoGluonMultilabelRegressor: Multiple price targets
    - AutoGluonCloudRegressor/Classifier/MultilabelRegressor: Cloud training
    """
    
    # Strategy metadata
    INTERFACE_VERSION = 3
    can_short = True
    
    # Minimal ROI designed to work with ML predictions
    minimal_roi = {
        "0": 0.05,
        "30": 0.03,
        "60": 0.02,
        "120": 0.01
    }
    
    # Stoploss
    stoploss = -0.10
    
    # Trailing stop
    trailing_stop = True
    trailing_stop_positive = 0.01
    trailing_stop_positive_offset = 0.02
    trailing_only_offset_is_reached = True
    
    # Timeframe
    timeframe = '5m'
    
    # Informative timeframes for multi-timeframe analysis
    informative_timeframes = ['15m', '1h', '4h']
    
    # Hyperparameters for entry/exit logic
    buy_confidence_threshold = DecimalParameter(0.5, 0.9, default=0.65, space='buy', optimize=True)
    sell_confidence_threshold = DecimalParameter(0.5, 0.9, default=0.65, space='sell', optimize=True)
    
    min_prediction_1h = DecimalParameter(0.001, 0.05, default=0.01, space='buy', optimize=True)
    min_prediction_4h = DecimalParameter(0.002, 0.10, default=0.02, space='buy', optimize=True)
    
    # FreqAI configuration
    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int, metadata: dict, **kwargs) -> DataFrame:
        """
        Expand features across all timeframes.
        Called for each informative timeframe and base timeframe.
        
        This is where we create the raw features that AutoGluon will use.
        """
        # Price features
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=14)
        dataframe['rsi_fast'] = ta.RSI(dataframe, timeperiod=7)
        dataframe['rsi_slow'] = ta.RSI(dataframe, timeperiod=21)
        
        # MACD
        macd = ta.MACD(dataframe)
        dataframe['macd'] = macd['macd']
        dataframe['macdsignal'] = macd['macdsignal']
        dataframe['macdhist'] = macd['macdhist']
        
        # Bollinger Bands
        bollinger = ta.BBANDS(dataframe, timeperiod=20)
        dataframe['bb_lowerband'] = bollinger['lowerband']
        dataframe['bb_middleband'] = bollinger['middleband']
        dataframe['bb_upperband'] = bollinger['upperband']
        dataframe['bb_percent'] = (dataframe['close'] - dataframe['bb_lowerband']) / (dataframe['bb_upperband'] - dataframe['bb_lowerband'])
        dataframe['bb_width'] = (dataframe['bb_upperband'] - dataframe['bb_lowerband']) / dataframe['bb_middleband']
        
        # EMA features
        dataframe['ema_9'] = ta.EMA(dataframe, timeperiod=9)
        dataframe['ema_21'] = ta.EMA(dataframe, timeperiod=21)
        dataframe['ema_50'] = ta.EMA(dataframe, timeperiod=50)
        dataframe['ema_100'] = ta.EMA(dataframe, timeperiod=100)
        dataframe['ema_200'] = ta.EMA(dataframe, timeperiod=200)
        
        # Price position relative to EMAs
        dataframe['price_above_ema_9'] = (dataframe['close'] > dataframe['ema_9']).astype(int)
        dataframe['price_above_ema_21'] = (dataframe['close'] > dataframe['ema_21']).astype(int)
        dataframe['price_above_ema_50'] = (dataframe['close'] > dataframe['ema_50']).astype(int)
        
        # ADX (trend strength)
        dataframe['adx'] = ta.ADX(dataframe, timeperiod=14)
        dataframe['plus_di'] = ta.PLUS_DI(dataframe, timeperiod=14)
        dataframe['minus_di'] = ta.MINUS_DI(dataframe, timeperiod=14)
        
        # ATR (volatility)
        dataframe['atr'] = ta.ATR(dataframe, timeperiod=14)
        dataframe['atr_percent'] = (dataframe['atr'] / dataframe['close']) * 100
        
        # Volume features
        dataframe['volume_mean'] = dataframe['volume'].rolling(window=20).mean()
        dataframe['volume_std'] = dataframe['volume'].rolling(window=20).std()
        dataframe['volume_zscore'] = (dataframe['volume'] - dataframe['volume_mean']) / dataframe['volume_std']
        
        # OBV (On Balance Volume)
        dataframe['obv'] = ta.OBV(dataframe)
        dataframe['obv_ema'] = ta.EMA(dataframe['obv'], timeperiod=20)
        
        # Momentum
        dataframe['mom'] = ta.MOM(dataframe, timeperiod=10)
        dataframe['roc'] = ta.ROC(dataframe, timeperiod=10)
        
        # Stochastic
        stoch = ta.STOCH(dataframe)
        dataframe['slowk'] = stoch['slowk']
        dataframe['slowd'] = stoch['slowd']
        
        # CCI (Commodity Channel Index)
        dataframe['cci'] = ta.CCI(dataframe, timeperiod=20)
        
        # Williams %R
        dataframe['willr'] = ta.WILLR(dataframe, timeperiod=14)
        
        # Price momentum features
        dataframe['pct_change_1'] = dataframe['close'].pct_change(1)
        dataframe['pct_change_5'] = dataframe['close'].pct_change(5)
        dataframe['pct_change_10'] = dataframe['close'].pct_change(10)
        dataframe['pct_change_20'] = dataframe['close'].pct_change(20)
        
        return dataframe
    
    def feature_engineering_expand_basic(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """
        Create basic features on base timeframe only.
        These features are specific to the trading timeframe.
        """
        # Candle patterns
        dataframe['cdl_doji'] = ta.CDLDOJI(dataframe)
        dataframe['cdl_hammer'] = ta.CDLHAMMER(dataframe)
        dataframe['cdl_engulfing'] = ta.CDLENGULFING(dataframe)
        dataframe['cdl_morning_star'] = ta.CDLMORNINGSTAR(dataframe)
        dataframe['cdl_shooting_star'] = ta.CDLSHOOTINGSTAR(dataframe)
        
        # High/Low features
        dataframe['high_low_range'] = (dataframe['high'] - dataframe['low']) / dataframe['close']
        dataframe['close_open_range'] = (dataframe['close'] - dataframe['open']) / dataframe['close']
        
        return dataframe
    
    def feature_engineering_standard(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """
        Create interaction features and derived features.
        Called after all expand functions.
        
        Includes advanced time series feature extraction using:
        - TSFEL: Statistical, temporal, and spectral features
        - TSFLEX: Fast multi-window feature extraction
        - TSFRESH: Comprehensive automated feature extraction
        """
        # Trend alignment across indicators
        dataframe['trend_alignment'] = (
            (dataframe['rsi'] > 50).astype(int) +
            (dataframe['macd'] > dataframe['macdsignal']).astype(int) +
            (dataframe['close'] > dataframe['ema_21']).astype(int) +
            (dataframe['adx'] > 25).astype(int)
        )
        
        # Volatility regime
        dataframe['vol_regime'] = pd.cut(
            dataframe['atr_percent'],
            bins=[0, 1, 2, 100],
            labels=['low', 'medium', 'high']
        )
        
        # RSI divergence (simple approximation)
        dataframe['rsi_slope'] = dataframe['rsi'].diff(5)
        dataframe['price_slope'] = dataframe['close'].pct_change(5)
        
        # ===================================================================
        # Advanced Time Series Feature Extraction
        # ===================================================================
        
        # -------------------------------------------------------------------
        # 1. TSFLEX - Fast Multi-Window Features
        # -------------------------------------------------------------------
        # Extract features across multiple time windows efficiently
        try:
            from tsflex.features import FeatureCollection, MultipleFeatureDescriptors
            
            # Create multi-window extractors for price and volume
            fc = FeatureCollection(
                MultipleFeatureDescriptors(
                    functions=[np.mean, np.std, np.min, np.max, np.median],
                    series_names=["close", "volume", "rsi"],
                    windows=[5, 10, 20, 50],  # Multiple lookback periods
                    strides=1
                )
            )
            
            # Calculate features
            features_df = fc.calculate(
                dataframe[['close', 'volume', 'rsi']], 
                return_df=True,
                approve_sparsity=True
            )
            
            # Add with FreqAI prefix
            for col in features_df.columns:
                # Shorten column name for readability
                short_name = col.replace('close', 'c').replace('volume', 'v').replace('rsi', 'r')
                dataframe[f"%-tsflex_{short_name}"] = features_df[col].values
                
        except Exception as e:
            logger.warning(f"TSFLEX extraction failed: {e}")
        
        # -------------------------------------------------------------------
        # 2. TSFEL - Signal Processing Features
        # -------------------------------------------------------------------
        # Extract statistical and spectral domain features
        try:
            import tsfel
            
            # Get statistical + spectral features
            cfg_stats = tsfel.get_features_by_domain('statistical')
            cfg_spectral = tsfel.get_features_by_domain('spectral')
            
            window_size = 30
            if len(dataframe) >= window_size:
                # Initialize feature columns
                tsfel_features = {}
                
                # Extract for price
                for i in range(window_size, len(dataframe)):
                    price_window = dataframe['close'].iloc[i-window_size:i].values.reshape(-1, 1)
                    
                    # Statistical features
                    stats = tsfel.time_series_features_extractor(
                        cfg_stats, price_window, fs=1, verbose=0
                    )
                    
                    # Store key features
                    if i == window_size:
                        for col in stats.columns[:8]:  # Top 8 statistical features
                            tsfel_features[f"%-tsfel_stats_{col}"] = []
                    
                    for col in stats.columns[:8]:
                        tsfel_features[f"%-tsfel_stats_{col}"].append(stats[col].iloc[0])
                
                # Add to dataframe (pad beginning with NaN)
                for feat_name, values in tsfel_features.items():
                    dataframe[feat_name] = [np.nan] * window_size + values
                        
        except Exception as e:
            logger.warning(f"TSFEL extraction failed: {e}")
        
        # -------------------------------------------------------------------
        # 3. TSFRESH - Minimal Selected Features
        # -------------------------------------------------------------------
        # Extract proven time series features with minimal config
        try:
            from tsfresh import extract_features
            from tsfresh.feature_extraction import MinimalFCParameters
            
            window_size = 40
            stride = 20  # Extract every 20 candles for performance
            
            if len(dataframe) >= window_size:
                ts_data = []
                
                # Create windows for multiple signals
                for i in range(window_size, len(dataframe), stride):
                    window = dataframe.iloc[i-window_size:i][['close', 'volume', 'rsi', 'macd']].copy()
                    window['id'] = i
                    window['time'] = range(len(window))
                    ts_data.append(window)
                
                if ts_data:
                    ts_df = pd.concat(ts_data)
                    
                    # Extract minimal features
                    extracted = extract_features(
                        ts_df,
                        column_id='id',
                        column_sort='time',
                        default_fc_parameters=MinimalFCParameters(),
                        disable_progressbar=True,
                        n_jobs=1
                    )
                    
                    # Select top features and map back
                    for col in extracted.columns[:15]:  # Top 15 features
                        clean_name = col.replace('__', '_').replace('close_', 'c_').replace('volume_', 'v_')[:60]
                        feature_name = f"%-tsfresh_{clean_name}"
                        
                        # Initialize column
                        dataframe[feature_name] = np.nan
                        
                        # Fill values
                        for idx in extracted.index:
                            if idx < len(dataframe):
                                dataframe.loc[dataframe.index[idx], feature_name] = extracted.loc[idx, col]
                                
        except Exception as e:
            logger.warning(f"TSFRESH extraction failed: {e}")
        
        # -------------------------------------------------------------------
        # PERFORMANCE TIPS:
        # -------------------------------------------------------------------
        # - TSFLEX is fastest: Use for real-time features
        # - TSFEL is medium: Good for signal processing
        # - TSFRESH is slowest: Use selectively on key signals
        # - Comment out libraries you don't need
        # - Increase stride values to reduce computation
        # - Use AutoGluon's feature importance to prune features
        # -------------------------------------------------------------------
        
        return dataframe
    
    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """
        Define target variables for AutoGluon to predict.
        
        For multi-label regression:
        - &-s_close_1h: 1-hour forward price change (%)
        - &-s_close_4h: 4-hour forward price change (%)
        - &-s_close_24h: 24-hour forward price change (%)
        
        For classification:
        - &-direction: 1 if price goes up in next 4 hours, 0 otherwise
        
        Note: Use AutoGluonMultilabelRegressor for multiple targets
              Use AutoGluonRegressor for single target
              Use AutoGluonClassifier for direction prediction
        """
        # Convert timeframe to periods
        timeframe_minutes = pd.Timedelta(self.timeframe).total_seconds() / 60
        
        # 1-hour forward price change
        periods_1h = int(60 / timeframe_minutes)
        dataframe['&-s_close_1h'] = (
            dataframe['close'].shift(-periods_1h) / dataframe['close'] - 1
        ) * 100
        
        # 4-hour forward price change
        periods_4h = int(240 / timeframe_minutes)
        dataframe['&-s_close_4h'] = (
            dataframe['close'].shift(-periods_4h) / dataframe['close'] - 1
        ) * 100
        
        # 24-hour forward price change
        periods_24h = int(1440 / timeframe_minutes)
        dataframe['&-s_close_24h'] = (
            dataframe['close'].shift(-periods_24h) / dataframe['close'] - 1
        ) * 100
        
        # Direction (classification target)
        dataframe['&-direction'] = (dataframe['&-s_close_4h'] > 0).astype(int)
        
        return dataframe
    
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Add FreqAI predictions and any additional indicators.
        """
        # FreqAI will add prediction columns automatically:
        # - For multi-label: '&-s_close_1h', '&-s_close_4h', '&-s_close_24h'
        # - For single target: target column name
        # - For classifier: probability columns
        
        # Add any post-prediction indicators here if needed
        dataframe = self.freqai.start(dataframe, metadata, self)
        
        # Calculate prediction confidence (if using classifier)
        if '&-direction_0' in dataframe.columns and '&-direction_1' in dataframe.columns:
            # Max probability as confidence
            dataframe['prediction_confidence'] = dataframe[['&-direction_0', '&-direction_1']].max(axis=1)
        
        return dataframe
    
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Entry logic using AutoGluon predictions.
        
        Strategy:
        - Enter long when multiple time horizons predict positive returns
        - Require trend confirmation from technical indicators
        - Use confidence threshold for risk management
        """
        conditions_long = []
        conditions_short = []
        
        # Check if we have multi-label predictions
        has_multilabel = all(col in dataframe.columns for col in ['&-s_close_1h', '&-s_close_4h', '&-s_close_24h'])
        
        if has_multilabel:
            # Multi-label strategy: all time horizons must be positive
            conditions_long.append(
                (dataframe['&-s_close_1h'] > self.min_prediction_1h.value) &
                (dataframe['&-s_close_4h'] > self.min_prediction_4h.value) &
                (dataframe['&-s_close_24h'] > 0)
            )
            
            conditions_short.append(
                (dataframe['&-s_close_1h'] < -self.min_prediction_1h.value) &
                (dataframe['&-s_close_4h'] < -self.min_prediction_4h.value) &
                (dataframe['&-s_close_24h'] < 0)
            )
        
        # Check if we have direction classifier
        if 'prediction_confidence' in dataframe.columns:
            conditions_long.append(
                (dataframe['&-direction'] == 1) &
                (dataframe['prediction_confidence'] > self.buy_confidence_threshold.value)
            )
            
            conditions_short.append(
                (dataframe['&-direction'] == 0) &
                (dataframe['prediction_confidence'] > self.buy_confidence_threshold.value)
            )
        
        # Trend confirmation (optional - improves quality of entries)
        trend_confirmation = (
            (dataframe['close'] > dataframe['ema_21']) &
            (dataframe['ema_9'] > dataframe['ema_21']) &
            (dataframe['rsi'] > 40) &
            (dataframe['rsi'] < 70) &
            (dataframe['adx'] > 20)
        )
        
        # Volume confirmation
        volume_ok = dataframe['volume'] > dataframe['volume_mean']
        
        # Combine conditions
        if len(conditions_long) > 0:
            dataframe.loc[
                reduce(lambda x, y: x & y, conditions_long) & 
                trend_confirmation &
                volume_ok &
                (dataframe['do_predict'] == 1),
                'enter_long'
            ] = 1
        
        if len(conditions_short) > 0:
            dataframe.loc[
                reduce(lambda x, y: x & y, conditions_short) &
                (dataframe['close'] < dataframe['ema_21']) &
                (dataframe['ema_9'] < dataframe['ema_21']) &
                volume_ok &
                (dataframe['do_predict'] == 1),
                'enter_short'
            ] = 1
        
        return dataframe
    
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Exit logic using AutoGluon predictions.
        
        Strategy:
        - Exit when predictions turn negative
        - Exit when confidence drops
        - Use trailing stop for profit protection
        """
        conditions_exit_long = []
        conditions_exit_short = []
        
        # Check multi-label predictions
        has_multilabel = all(col in dataframe.columns for col in ['&-s_close_1h', '&-s_close_4h'])
        
        if has_multilabel:
            # Exit long when short-term outlook turns negative
            conditions_exit_long.append(
                (dataframe['&-s_close_1h'] < 0) |
                (dataframe['&-s_close_4h'] < -0.01)
            )
            
            # Exit short when short-term outlook turns positive
            conditions_exit_short.append(
                (dataframe['&-s_close_1h'] > 0) |
                (dataframe['&-s_close_4h'] > 0.01)
            )
        
        # Check direction classifier confidence
        if 'prediction_confidence' in dataframe.columns:
            low_confidence = dataframe['prediction_confidence'] < self.sell_confidence_threshold.value
            
            conditions_exit_long.append(
                low_confidence |
                (dataframe['&-direction'] == 0)
            )
            
            conditions_exit_short.append(
                low_confidence |
                (dataframe['&-direction'] == 1)
            )
        
        # Technical exit signals
        overbought = dataframe['rsi'] > 75
        oversold = dataframe['rsi'] < 25
        
        # Combine conditions
        if len(conditions_exit_long) > 0:
            dataframe.loc[
                (reduce(lambda x, y: x | y, conditions_exit_long) | overbought) &
                (dataframe['do_predict'] == 1),
                'exit_long'
            ] = 1
        
        if len(conditions_exit_short) > 0:
            dataframe.loc[
                (reduce(lambda x, y: x | y, conditions_exit_short) | oversold) &
                (dataframe['do_predict'] == 1),
                'exit_short'
            ] = 1
        
        return dataframe
    
    def leverage(self, pair: str, current_time, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str, side: str,
                 **kwargs) -> float:
        """
        Dynamic leverage based on prediction confidence.
        
        Higher confidence = higher leverage (up to max)
        Lower confidence = lower leverage
        """
        # Get current dataframe
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        
        if len(dataframe) == 0:
            return 1.0
        
        # Get latest prediction confidence
        if 'prediction_confidence' in dataframe.columns:
            confidence = dataframe['prediction_confidence'].iloc[-1]
            
            # Scale leverage: 1x at 50% confidence, max at 90%+
            confidence_factor = max(0, min(1, (confidence - 0.5) / 0.4))
            return 1.0 + (max_leverage - 1.0) * confidence_factor
        
        return 1.0
