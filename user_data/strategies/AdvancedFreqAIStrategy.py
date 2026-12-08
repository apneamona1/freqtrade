"""
Advanced FreqAI Strategy - Bone Structure
==========================================
This is a skeleton/bone structure for an advanced Freqtrade strategy 
using the FreqAI module for machine learning predictions.

All required methods are defined with placeholder logic that can be 
populated with advanced indicators and features later.
"""

from freqtrade.strategy import IStrategy, DecimalParameter, IntParameter, stoploss_from_absolute
from freqtrade.persistence import Trade
from pandas import DataFrame
from datetime import datetime
import pandas as pd
import numpy as np
import talib.abstract as ta
from typing import Optional
import logging
from scipy import stats
from scipy.signal import find_peaks

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from indicators.dynamic_stoploss import custom_stoploss

logger = logging.getLogger(__name__)


class AdvancedFreqAIStrategy(IStrategy):
    """
    Advanced FreqAI Strategy with comprehensive ML integration
    
    Key Components:
    - Feature engineering across multiple timeframes
    - ML-based predictions for entry/exit signals
    - Risk management with dynamic parameters
    - Multi-target prediction capability
    """
    
    # ==================== STRATEGY METADATA ====================
    
    INTERFACE_VERSION = 3
    
    # Strategy identification
    strategy_name = "AdvancedFreqAIStrategy"
    strategy_version = "1.0.0"
    
    # Timeframe for the strategy
    timeframe = '5m'
    
    # Startup candle count (must cover longest indicator period)
    startup_candle_count: int = 100
    
    # Can short (set to True for futures/margin trading)
    can_short: bool = False
    
    
    # ==================== ROI & STOPLOSS ====================
    
    # Minimal ROI designed for the strategy
    minimal_roi = {
        "0": 0.10,      # 10% profit target
        "30": 0.05,     # After 30 minutes, accept 5%
        "60": 0.02,     # After 1 hour, accept 2%
        "120": 0.01     # After 2 hours, accept 1%
    }
    
    # Stoploss
    stoploss = -0.05  # 5% hard stoploss
    
    # Trailing stoploss
    trailing_stop = True
    trailing_stop_positive = 0.01
    trailing_stop_positive_offset = 0.02
    trailing_only_offset_is_reached = True
    
    # Enable custom stoploss callback
    use_custom_stoploss = True
    
    
    # ==================== HYPEROPT PARAMETERS ====================
    # These can be optimized while keeping feature engineering fixed
    
    # Entry threshold - minimum predicted return to enter
    entry_prediction_threshold = DecimalParameter(
        0.001, 0.010, default=0.005, decimals=3, space="buy", optimize=True
    )
    
    # Exit threshold - predicted return to exit
    exit_prediction_threshold = DecimalParameter(
        -0.005, 0.002, default=0.0, decimals=3, space="sell", optimize=True
    )
    
    # Prediction confidence minimum (DI score)
    prediction_confidence_min = DecimalParameter(
        0.5, 1.0, default=0.8, decimals=2, space="buy", optimize=True
    )
    
    
    # ==================== FREQAI CORE METHOD ====================
    
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Main entry point for FreqAI
        
        This method is called by Freqtrade and FreqAI injects predictions here.
        The FreqAI engine will:
        1. Call feature_engineering methods to create features
        2. Call set_freqai_targets to define what to predict
        3. Train/load ML model
        4. Add predictions to dataframe as columns with & prefix
        5. Add 'do_predict' column indicating prediction confidence
        
        Returns:
            dataframe: Enhanced with ML predictions and confidence scores
        """
        # FreqAI magic happens here - features + predictions added to dataframe
        dataframe = self.freqai.start(dataframe, metadata, self)
        
        # Calculate custom stoploss indicator (ATR-based dynamic stoploss)
        if custom_stoploss is not None:
            dataframe = custom_stoploss(
                dataframe,
                period=10,
                multiplier=3.0,
                hardstop=-0.06,
                column="low"
            )
        
        return dataframe
    
    
    # ==================== FEATURE ENGINEERING - EXPANDABLE ====================
    
    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Feature Engineering - Automatically Expanded
        
        Features defined here are automatically calculated for EACH period
        specified in config's 'indicator_periods_candles' parameter.
        
        Example: If indicator_periods_candles = [10, 20, 40]
                 Then %-rsi-all will become: %-rsi-all-10, %-rsi-all-20, %-rsi-all-40
        
        All feature columns use '-all' suffix to indicate they come from this method.
        
        Indicators implemented (TA-Lib):
        - Overlap Studies: BBANDS, DEMA, EMA, KAMA, MA, SMA, T3, TEMA, TRIMA, WMA
        - Momentum: ADX, APO, CCI, CMO, DX, MFI, MINUS_DI, MINUS_DM, PLUS_DI, PLUS_DM, RSI
        - Volatility: ATR
        - Statistical: BETA, CORREL, LINEARREG, LINEARREG_ANGLE, LINEARREG_INTERCEPT,
                      LINEARREG_SLOPE, STDDEV, TSF, VAR
        
        Args:
            dataframe: OHLCV data
            period: Current period being calculated (from indicator_periods_candles)
            metadata: Pair metadata
        
        Returns:
            dataframe: With new features (must be prefixed with %-)
        """
        
        # =====================================================================
        # OVERLAP STUDIES (Moving Averages and Bands)
        # =====================================================================
        
        # Bollinger Bands - Returns upper, middle, lower bands
        bollinger = ta.BBANDS(dataframe, timeperiod=period, nbdevup=2.0, nbdevdn=2.0)
        dataframe[f"%-bb_upper-all-{period}"] = bollinger["upperband"]
        dataframe[f"%-bb_middle-all-{period}"] = bollinger["middleband"]
        dataframe[f"%-bb_lower-all-{period}"] = bollinger["lowerband"]
        
        # Bollinger Band Width (volatility measure)
        # Guard against division by zero when middle band is zero (shouldn't happen but safety first)
        bb_middle_safe = bollinger["middleband"].replace(0, np.nan)
        dataframe[f"%-bb_width-all-{period}"] = (
            (bollinger["upperband"] - bollinger["lowerband"]) / bb_middle_safe
        )
        
        # Bollinger Band %B (price position within bands)
        # Guard against division by zero when bands are flat
        bb_range = bollinger["upperband"] - bollinger["lowerband"]
        bb_range_safe = bb_range.replace(0, np.nan)
        dataframe[f"%-bb_percent-all-{period}"] = (
            (dataframe["close"] - bollinger["lowerband"]) / bb_range_safe
        )
        
        # DEMA - Double Exponential Moving Average
        dataframe[f"%-dema-all-{period}"] = ta.DEMA(dataframe, timeperiod=period)
        
        # EMA - Exponential Moving Average
        dataframe[f"%-ema-all-{period}"] = ta.EMA(dataframe, timeperiod=period)
        
        # KAMA - Kaufman Adaptive Moving Average
        dataframe[f"%-kama-all-{period}"] = ta.KAMA(dataframe, timeperiod=period)
        
        # MA - Moving Average (default type=0 is SMA)
        dataframe[f"%-ma-all-{period}"] = ta.MA(dataframe, timeperiod=period, matype=0)
        
        # SMA - Simple Moving Average
        dataframe[f"%-sma-all-{period}"] = ta.SMA(dataframe, timeperiod=period)
        
        # T3 - Triple Exponential Moving Average (T3)
        dataframe[f"%-t3-all-{period}"] = ta.T3(dataframe, timeperiod=period, vfactor=0.7)
        
        # TEMA - Triple Exponential Moving Average
        dataframe[f"%-tema-all-{period}"] = ta.TEMA(dataframe, timeperiod=period)
        
        # TRIMA - Triangular Moving Average
        dataframe[f"%-trima-all-{period}"] = ta.TRIMA(dataframe, timeperiod=period)
        
        # WMA - Weighted Moving Average
        dataframe[f"%-wma-all-{period}"] = ta.WMA(dataframe, timeperiod=period)
        
        # Price relative to moving averages (useful for ML)
        dataframe[f"%-close_over_sma-all-{period}"] = (
            dataframe["close"] / dataframe[f"%-sma-all-{period}"]
        )
        dataframe[f"%-close_over_ema-all-{period}"] = (
            dataframe["close"] / dataframe[f"%-ema-all-{period}"]
        )
        
        # =====================================================================
        # MOMENTUM INDICATORS
        # =====================================================================
        
        # ADX - Average Directional Movement Index
        dataframe[f"%-adx-all-{period}"] = ta.ADX(dataframe, timeperiod=period)
        
        # APO - Absolute Price Oscillator
        dataframe[f"%-apo-all-{period}"] = ta.APO(
            dataframe, fastperiod=period, slowperiod=period * 2, matype=0
        )
        
        # CCI - Commodity Channel Index
        dataframe[f"%-cci-all-{period}"] = ta.CCI(dataframe, timeperiod=period)
        
        # CMO - Chande Momentum Oscillator
        dataframe[f"%-cmo-all-{period}"] = ta.CMO(dataframe, timeperiod=period)
        
        # DX - Directional Movement Index
        dataframe[f"%-dx-all-{period}"] = ta.DX(dataframe, timeperiod=period)
        
        # MFI - Money Flow Index (requires volume)
        dataframe[f"%-mfi-all-{period}"] = ta.MFI(dataframe, timeperiod=period)
        
        # MINUS_DI - Minus Directional Indicator (MDI)
        dataframe[f"%-minus_di-all-{period}"] = ta.MINUS_DI(dataframe, timeperiod=period)
        
        # MINUS_DM - Minus Directional Movement (MDM)
        dataframe[f"%-minus_dm-all-{period}"] = ta.MINUS_DM(dataframe, timeperiod=period)
        
        # PLUS_DI - Plus Directional Indicator (PDI)
        dataframe[f"%-plus_di-all-{period}"] = ta.PLUS_DI(dataframe, timeperiod=period)
        
        # PLUS_DM - Plus Directional Movement (PDM)
        dataframe[f"%-plus_dm-all-{period}"] = ta.PLUS_DM(dataframe, timeperiod=period)
        
        # RSI - Relative Strength Index
        dataframe[f"%-rsi-all-{period}"] = ta.RSI(dataframe, timeperiod=period)
        
        # DI Difference (trend strength direction)
        dataframe[f"%-di_diff-all-{period}"] = (
            dataframe[f"%-plus_di-all-{period}"] - dataframe[f"%-minus_di-all-{period}"]
        )
        
        # =====================================================================
        # VOLATILITY INDICATORS
        # =====================================================================
        
        # ATR - Average True Range
        dataframe[f"%-atr-all-{period}"] = ta.ATR(dataframe, timeperiod=period)
        
        # ATR as percentage of close (normalized volatility)
        dataframe[f"%-atr_percent-all-{period}"] = (
            dataframe[f"%-atr-all-{period}"] / dataframe["close"] * 100
        )
        
        # =====================================================================
        # STATISTICAL FUNCTIONS
        # =====================================================================
        
        # BETA - Beta (requires high and low prices)
        dataframe[f"%-beta-all-{period}"] = ta.BETA(
            dataframe["high"], dataframe["low"], timeperiod=period
        )
        
        # CORREL - Pearson's Correlation Coefficient (high vs low)
        dataframe[f"%-correl-all-{period}"] = ta.CORREL(
            dataframe["high"], dataframe["low"], timeperiod=period
        )
        
        # LINEARREG - Linear Regression
        dataframe[f"%-linearreg-all-{period}"] = ta.LINEARREG(
            dataframe["close"], timeperiod=period
        )
        
        # LINEARREG_ANGLE - Linear Regression Angle
        dataframe[f"%-linearreg_angle-all-{period}"] = ta.LINEARREG_ANGLE(
            dataframe["close"], timeperiod=period
        )
        
        # LINEARREG_INTERCEPT - Linear Regression Intercept
        dataframe[f"%-linearreg_intercept-all-{period}"] = ta.LINEARREG_INTERCEPT(
            dataframe["close"], timeperiod=period
        )
        
        # LINEARREG_SLOPE - Linear Regression Slope
        dataframe[f"%-linearreg_slope-all-{period}"] = ta.LINEARREG_SLOPE(
            dataframe["close"], timeperiod=period
        )
        
        # STDDEV - Standard Deviation
        dataframe[f"%-stddev-all-{period}"] = ta.STDDEV(
            dataframe["close"], timeperiod=period, nbdev=1.0
        )
        
        # TSF - Time Series Forecast
        dataframe[f"%-tsf-all-{period}"] = ta.TSF(dataframe["close"], timeperiod=period)
        
        # VAR - Variance
        dataframe[f"%-var-all-{period}"] = ta.VAR(
            dataframe["close"], timeperiod=period, nbdev=1.0
        )
        
        # =====================================================================
        # DERIVED STATISTICAL FEATURES
        # =====================================================================
        
        # Coefficient of Variation (normalized standard deviation)
        dataframe[f"%-cv-all-{period}"] = (
            dataframe[f"%-stddev-all-{period}"] / dataframe[f"%-sma-all-{period}"]
        )
        
        # Price vs Linear Regression (deviation from trend)
        dataframe[f"%-close_vs_linreg-all-{period}"] = (
            dataframe["close"] - dataframe[f"%-linearreg-all-{period}"]
        )
        
        # Price vs TSF (deviation from forecast)
        dataframe[f"%-close_vs_tsf-all-{period}"] = (
            dataframe["close"] - dataframe[f"%-tsf-all-{period}"]
        )
        
        return dataframe
    
    
    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Feature Engineering - Basic (No Auto-Expansion)
        
        Features here are calculated ONCE for the base pair/timeframe.
        Use this for features that don't need multiple periods.
        
        Args:
            dataframe: OHLCV data
            metadata: Pair metadata
        
        Returns:
            dataframe: With new features (must be prefixed with %-)
            
        TODO: Populate with single-calculation features
        - Volume analysis
        - Volatility measures
        - Price momentum (pct_change, returns)
        - Raw OHLCV transformations
        """
        
        # =====================================================================
        # HILBERT TRANSFORM INDICATORS
        # These indicators use Hilbert Transform for cycle analysis
        # None require period parameters - they adapt automatically
        # =====================================================================
        
        # HT_DCPERIOD - Hilbert Transform Dominant Cycle Period
        # Measures the dominant cycle period of the price data
        dataframe["%-ht_dcperiod-basic"] = ta.HT_DCPERIOD(dataframe["close"])
        
        # HT_DCPHASE - Hilbert Transform Dominant Cycle Phase
        # Measures the phase of the dominant cycle
        dataframe["%-ht_dcphase-basic"] = ta.HT_DCPHASE(dataframe["close"])
        
        # HT_PHASOR - Hilbert Transform Phasor Components
        # Returns inphase and quadrature components for cycle analysis
        ht_phasor = ta.HT_PHASOR(dataframe["close"])
        dataframe["%-ht_phasor_inphase-basic"] = ht_phasor["inphase"]
        dataframe["%-ht_phasor_quadrature-basic"] = ht_phasor["quadrature"]
        
        # HT_SINE - Hilbert Transform SineWave
        # Returns sine and leadsine for cycle turning point detection
        ht_sine = ta.HT_SINE(dataframe["close"])
        dataframe["%-ht_sine-basic"] = ht_sine["sine"]
        dataframe["%-ht_leadsine-basic"] = ht_sine["leadsine"]
        
        # HT_TRENDLINE - Hilbert Transform Instantaneous Trendline
        # Smoothed trendline that adapts to market cycles
        dataframe["%-ht_trendline-basic"] = ta.HT_TRENDLINE(dataframe["close"])
        
        # HT_TRENDMODE - Hilbert Transform Trend vs Cycle Mode
        # Returns 1 for trending mode, 0 for cycling mode
        dataframe["%-ht_trendmode-basic"] = ta.HT_TRENDMODE(dataframe["close"])
        
        # =====================================================================
        # DERIVED HILBERT FEATURES
        # =====================================================================
        
        # Price vs Trendline (deviation from adaptive trend)
        dataframe["%-close_vs_ht_trendline-basic"] = (
            dataframe["close"] - dataframe["%-ht_trendline-basic"]
        )
        
        # Sine crossover signal (sine crossing above leadsine suggests uptrend)
        dataframe["%-ht_sine_diff-basic"] = (
            dataframe["%-ht_sine-basic"] - dataframe["%-ht_leadsine-basic"]
        )
        
        # =====================================================================
        # MAMA - MESA Adaptive Moving Average
        # Adapts to price movements using Hilbert Transform
        # Returns mama (adaptive MA) and fama (following adaptive MA)
        # =====================================================================
        
        mama = ta.MAMA(dataframe["close"], fastlimit=0.5, slowlimit=0.05)
        dataframe["%-mama-basic"] = mama["mama"]
        dataframe["%-fama-basic"] = mama["fama"]
        
        # MAMA/FAMA crossover signal (mama above fama is bullish)
        dataframe["%-mama_fama_diff-basic"] = mama["mama"] - mama["fama"]
        
        # Price vs MAMA (deviation from adaptive average)
        dataframe["%-close_vs_mama-basic"] = dataframe["close"] - mama["mama"]
        
        # =====================================================================
        # BOP - Balance of Power
        # Measures the strength of buyers vs sellers
        # Range: -1 to +1 (positive = buyers dominant, negative = sellers dominant)
        # =====================================================================
        
        dataframe["%-bop-basic"] = ta.BOP(
            dataframe["open"], 
            dataframe["high"], 
            dataframe["low"], 
            dataframe["close"]
        )
        
        # =====================================================================
        # OBV - On Balance Volume
        # Cumulative volume indicator that relates volume to price change
        # =====================================================================
        
        dataframe["%-obv-basic"] = ta.OBV(dataframe["close"], dataframe["volume"])
        
        # OBV normalized by recent average volume (for cross-pair comparability)
        obv_mean = dataframe["%-obv-basic"].rolling(20).mean()
        obv_std = dataframe["%-obv-basic"].rolling(20).std()
        # Guard against division by zero
        obv_std_safe = obv_std.replace(0, np.nan)
        dataframe["%-obv_zscore-basic"] = (
            (dataframe["%-obv-basic"] - obv_mean) / obv_std_safe
        )
        
        # OBV rate of change (momentum of volume flow)
        dataframe["%-obv_roc-basic"] = dataframe["%-obv-basic"].pct_change(5) * 100
        
        # =====================================================================
        # VOLUME ANALYSIS
        # =====================================================================
        
        dataframe["%-volume_mean_10-basic"] = dataframe["volume"].rolling(10).mean()
        
        # Volume relative to moving average
        vol_ma_safe = dataframe["%-volume_mean_10-basic"].replace(0, np.nan)
        dataframe["%-volume_ratio-basic"] = dataframe["volume"] / vol_ma_safe
        
        # =====================================================================
        # PRICE CHANGES
        # =====================================================================
        
        dataframe["%-pct_change-basic"] = dataframe["close"].pct_change()
        
        # Log returns (better for statistical analysis)
        dataframe["%-log_return-basic"] = np.log(
            dataframe["close"] / dataframe["close"].shift(1)
        )
        
        return dataframe
    
    
    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Feature Engineering - Standard (Final Stage)
        
        This runs AFTER expand_all and expand_basic.
        Use for:
        - Features combining previously created features
        - Time-based features (hour, day of week)
        - Statistical transformations of existing features
        
        Args:
            dataframe: OHLCV data with features from previous methods
            metadata: Pair metadata
        
        Returns:
            dataframe: With final features (must be prefixed with %-)
            
        TODO: Populate with combined and derived features
        - Rolling statistics on features (mean, std, skew)
        - Feature interactions and ratios
        - Time-based features
        - Normalization and scaling
        """
        
        # =====================================================================
        # TIME-BASED FEATURES
        # =====================================================================
        
        dataframe["%-hour_of_day"] = (dataframe["date"].dt.hour) / 24
        dataframe["%-day_of_week"] = (dataframe["date"].dt.dayofweek) / 7
        dataframe["%-month_of_year"] = (dataframe["date"].dt.month) / 12
        dataframe["%-is_weekend"] = (dataframe["date"].dt.dayofweek >= 5).astype(int)
        
        # Trading session indicators (crypto trades 24/7 but volume patterns exist)
        hour = dataframe["date"].dt.hour
        dataframe["%-is_asia_session"] = ((hour >= 0) & (hour < 8)).astype(int)
        dataframe["%-is_europe_session"] = ((hour >= 8) & (hour < 16)).astype(int)
        dataframe["%-is_us_session"] = ((hour >= 16) & (hour < 24)).astype(int)
        
        # =====================================================================
        # TSFRESH-INSPIRED FEATURES (Statistical Features)
        # Rolling window implementations of tsfresh's core features
        # =====================================================================
        
        window = 20  # Default window for rolling calculations
        close = dataframe["close"]
        
        # --- Descriptive Statistics ---
        dataframe["%-tsfresh_mean"] = close.rolling(window).mean()
        dataframe["%-tsfresh_std"] = close.rolling(window).std()
        dataframe["%-tsfresh_var"] = close.rolling(window).var()
        dataframe["%-tsfresh_median"] = close.rolling(window).median()
        dataframe["%-tsfresh_min"] = close.rolling(window).min()
        dataframe["%-tsfresh_max"] = close.rolling(window).max()
        
        # Range and position within range
        dataframe["%-tsfresh_range"] = (
            dataframe["%-tsfresh_max"] - dataframe["%-tsfresh_min"]
        )
        range_safe = dataframe["%-tsfresh_range"].replace(0, np.nan)
        dataframe["%-tsfresh_range_ratio"] = (
            (close - dataframe["%-tsfresh_min"]) / range_safe
        )
        
        # --- Distribution Shape ---
        dataframe["%-tsfresh_skewness"] = close.rolling(window).skew()
        dataframe["%-tsfresh_kurtosis"] = close.rolling(window).kurt()
        
        # Quantiles
        dataframe["%-tsfresh_quantile_25"] = close.rolling(window).quantile(0.25)
        dataframe["%-tsfresh_quantile_75"] = close.rolling(window).quantile(0.75)
        dataframe["%-tsfresh_iqr"] = (
            dataframe["%-tsfresh_quantile_75"] - dataframe["%-tsfresh_quantile_25"]
        )
        
        # --- Change and Trend Features ---
        dataframe["%-tsfresh_abs_change"] = close.diff().abs()
        dataframe["%-tsfresh_abs_sum_of_changes"] = (
            close.diff().abs().rolling(window).sum()
        )
        dataframe["%-tsfresh_mean_abs_change"] = (
            close.diff().abs().rolling(window).mean()
        )
        dataframe["%-tsfresh_mean_change"] = close.diff().rolling(window).mean()
        
        # Count above/below mean
        rolling_mean = close.rolling(window).mean()
        dataframe["%-tsfresh_count_above_mean"] = (
            (close > rolling_mean).rolling(window).sum()
        )
        dataframe["%-tsfresh_count_below_mean"] = (
            (close < rolling_mean).rolling(window).sum()
        )
        
        # Last location of max/min (normalized)
        def last_location_of_max(x):
            if len(x) == 0:
                return np.nan
            return (len(x) - 1 - np.argmax(x[::-1])) / len(x)
        
        def last_location_of_min(x):
            if len(x) == 0:
                return np.nan
            return (len(x) - 1 - np.argmin(x[::-1])) / len(x)
        
        dataframe["%-tsfresh_last_loc_max"] = (
            close.rolling(window).apply(last_location_of_max, raw=True)
        )
        dataframe["%-tsfresh_last_loc_min"] = (
            close.rolling(window).apply(last_location_of_min, raw=True)
        )
        
        # --- Complexity and Entropy Features ---
        # Sample entropy approximation using standard deviation of differences
        dataframe["%-tsfresh_complexity"] = (
            close.diff().abs().rolling(window).std()
        )
        
        # Approximate entropy using ratio of unique values
        def count_unique_ratio(x):
            return len(np.unique(x)) / len(x) if len(x) > 0 else np.nan
        
        dataframe["%-tsfresh_unique_ratio"] = (
            close.rolling(window).apply(count_unique_ratio, raw=True)
        )
        
        # =====================================================================
        # TSFLEX-INSPIRED FEATURES (Efficient Rolling Features)
        # Multi-scale features at different window sizes
        # =====================================================================
        
        for w in [5, 10, 30]:
            suffix = f"_w{w}"
            
            # Basic rolling stats at multiple scales
            dataframe[f"%-tsflex_mean{suffix}"] = close.rolling(w).mean()
            dataframe[f"%-tsflex_std{suffix}"] = close.rolling(w).std()
            
            # Slope (linear regression coefficient)
            def calc_slope(x):
                if len(x) < 2:
                    return np.nan
                return np.polyfit(range(len(x)), x, 1)[0]
            
            dataframe[f"%-tsflex_slope{suffix}"] = (
                close.rolling(w).apply(calc_slope, raw=True)
            )
            
            # Rate of change
            dataframe[f"%-tsflex_roc{suffix}"] = close.pct_change(w) * 100
            
            # Momentum (difference from n periods ago)
            dataframe[f"%-tsflex_momentum{suffix}"] = close - close.shift(w)
            
            # Acceleration (change of change)
            dataframe[f"%-tsflex_accel{suffix}"] = (
                close.diff().diff().rolling(w).mean()
            )
        
        # Cross-window features (comparing different timeframes)
        mean_5 = dataframe["%-tsflex_mean_w5"]
        mean_30 = dataframe["%-tsflex_mean_w30"]
        mean_30_safe = mean_30.replace(0, np.nan)
        dataframe["%-tsflex_mean_ratio_5_30"] = mean_5 / mean_30_safe
        
        std_5 = dataframe["%-tsflex_std_w5"]
        std_30 = dataframe["%-tsflex_std_w30"]
        std_30_safe = std_30.replace(0, np.nan)
        dataframe["%-tsflex_std_ratio_5_30"] = std_5 / std_30_safe
        
        # =====================================================================
        # TSFEL-INSPIRED FEATURES (Signal Processing Features)
        # Spectral and statistical signal features
        # =====================================================================
        
        # --- Temporal Domain Features ---
        
        # Zero crossing rate (how often price crosses its mean)
        def zero_crossing_rate(x):
            x_centered = x - np.mean(x)
            return np.sum(np.abs(np.diff(np.sign(x_centered)))) / (2 * len(x))
        
        dataframe["%-tsfel_zero_crossing_rate"] = (
            close.rolling(window).apply(zero_crossing_rate, raw=True)
        )
        
        # Mean crossing rate
        def mean_crossing_rate(x):
            mean_val = np.mean(x)
            crossings = np.sum(np.abs(np.diff(np.sign(x - mean_val))))
            return crossings / (2 * (len(x) - 1)) if len(x) > 1 else 0
        
        dataframe["%-tsfel_mean_crossing_rate"] = (
            close.rolling(window).apply(mean_crossing_rate, raw=True)
        )
        
        # Interquartile range
        dataframe["%-tsfel_interquartile_range"] = dataframe["%-tsfresh_iqr"]
        
        # Mean absolute deviation
        def mean_abs_deviation(x):
            return np.mean(np.abs(x - np.mean(x)))
        
        dataframe["%-tsfel_mean_abs_deviation"] = (
            close.rolling(window).apply(mean_abs_deviation, raw=True)
        )
        
        # Median absolute deviation
        def median_abs_deviation(x):
            return np.median(np.abs(x - np.median(x)))
        
        dataframe["%-tsfel_median_abs_deviation"] = (
            close.rolling(window).apply(median_abs_deviation, raw=True)
        )
        
        # Root mean square
        def rms(x):
            return np.sqrt(np.mean(x ** 2))
        
        dataframe["%-tsfel_rms"] = close.rolling(window).apply(rms, raw=True)
        
        # --- Peak Features ---
        
        # Count of local maxima/minima in window
        def count_peaks(x):
            if len(x) < 3:
                return 0
            peaks, _ = find_peaks(x)
            return len(peaks)
        
        def count_troughs(x):
            if len(x) < 3:
                return 0
            troughs, _ = find_peaks(-x)
            return len(troughs)
        
        dataframe["%-tsfel_peak_count"] = (
            close.rolling(window).apply(count_peaks, raw=True)
        )
        dataframe["%-tsfel_trough_count"] = (
            close.rolling(window).apply(count_troughs, raw=True)
        )
        
        # --- Autocorrelation Features ---
        
        # Autocorrelation at lag 1
        def autocorr_lag1(x):
            if len(x) < 2:
                return np.nan
            return pd.Series(x).autocorr(lag=1)
        
        dataframe["%-tsfel_autocorr_lag1"] = (
            close.rolling(window).apply(autocorr_lag1, raw=True)
        )
        
        # Partial autocorrelation approximation (difference of autocorrelations)
        def autocorr_lag5(x):
            if len(x) < 6:
                return np.nan
            return pd.Series(x).autocorr(lag=5)
        
        dataframe["%-tsfel_autocorr_lag5"] = (
            close.rolling(window).apply(autocorr_lag5, raw=True)
        )
        
        # --- Energy and Power Features ---
        
        # Signal energy (sum of squared values)
        def signal_energy(x):
            return np.sum(x ** 2)
        
        dataframe["%-tsfel_energy"] = (
            close.rolling(window).apply(signal_energy, raw=True)
        )
        
        # Average power
        def avg_power(x):
            return np.mean(x ** 2)
        
        dataframe["%-tsfel_avg_power"] = (
            close.rolling(window).apply(avg_power, raw=True)
        )
        
        # --- ECDF Features (Empirical CDF) ---
        
        # Percentile of current value within window
        def ecdf_percentile(x):
            current = x[-1]
            return np.sum(x <= current) / len(x)
        
        dataframe["%-tsfel_ecdf_percentile"] = (
            close.rolling(window).apply(ecdf_percentile, raw=True)
        )
        
        # =====================================================================
        # VOLUME-BASED SIGNAL FEATURES
        # =====================================================================
        
        volume = dataframe["volume"]
        
        # Volume-weighted features
        dataframe["%-tsfel_volume_rms"] = volume.rolling(window).apply(rms, raw=True)
        dataframe["%-tsfel_volume_skew"] = volume.rolling(window).skew()
        dataframe["%-tsfel_volume_autocorr"] = (
            volume.rolling(window).apply(autocorr_lag1, raw=True)
        )
        
        # Price-volume correlation
        def rolling_corr(window_size):
            return close.rolling(window_size).corr(volume)
        
        dataframe["%-tsfel_price_volume_corr"] = rolling_corr(window)
        
        # =====================================================================
        # FEATURE COMBINATIONS
        # =====================================================================
        
        # Normalized close position (current close relative to recent range)
        dataframe["%-normalized_close"] = (
            (close - dataframe["%-tsfresh_min"]) / 
            dataframe["%-tsfresh_range"].replace(0, np.nan)
        )
        
        # Volatility-adjusted returns
        std_safe = dataframe["%-tsfresh_std"].replace(0, np.nan)
        dataframe["%-sharpe_proxy"] = (
            dataframe["%-tsfresh_mean_change"] / std_safe
        )
        
        return dataframe
    
    
    # ==================== TARGET DEFINITION ====================
    
    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Define ML Prediction Targets (Labels)
        
        This defines what the ML model should predict.
        Targets are future values that the model learns to forecast.
        
        Target naming convention: Must be prefixed with &-
        
        Common target types:
        - Future price movement (regression)
        - Future profit/loss (regression)
        - Up/down direction (classification)
        - Volatility (regression)
        - Multi-step ahead predictions
        
        Args:
            dataframe: OHLCV data with all features
            metadata: Pair metadata
        
        Returns:
            dataframe: With prediction targets (must be prefixed with &-)
            
        TODO: Define prediction targets
        - Primary target: What to predict (price change, direction, etc.)
        - Secondary targets: Additional predictions for ensemble
        - Multi-horizon: Short, medium, long term predictions
        """
        
        # === PRIMARY TARGET: Future price change ===
        # Predict average return over next N candles
        # TODO: Customize label_period_candles in config
        label_period = self.freqai_info.get("feature_parameters", {}).get(
            "label_period_candles", 24
        )
        
        # Calculate forward-looking return
        dataframe["&-s_close"] = (
            dataframe["close"]
            .shift(-label_period)  # Look ahead
            .rolling(label_period)  # Average over period
            .mean()
            / dataframe["close"]  # Ratio to current price
            - 1  # Convert to percentage change
        )
        
        # === SECONDARY TARGETS ===
        # TODO: Add more prediction targets
        # - Direction (up/down) for classification
        # - Volatility prediction
        # - Maximum favorable excursion
        # - Maximum adverse excursion
        
        # Example classification target (up/down)
        # dataframe["&-s_direction"] = np.where(
        #     dataframe["&-s_close"] > 0, 'up', 'down'
        # )
        
        return dataframe
    
    
    # ==================== ENTRY LOGIC ====================
    
    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Entry Signal Logic Using ML Predictions
        
        This method defines when to enter trades based on:
        - ML model predictions (&- columns)
        - Prediction confidence (do_predict)
        - Additional filters and conditions
        
        Args:
            dataframe: Complete dataframe with predictions
            metadata: Pair metadata
        
        Returns:
            dataframe: With 'enter_long' (and 'enter_short' if enabled) columns
            
        TODO: Implement entry logic
        - Use prediction thresholds
        - Add confirmation filters
        - Risk management conditions
        - Market regime filters
        """
        
        # Long entry conditions
        conditions_long = []
        
        # Condition 1: Positive prediction above threshold
        conditions_long.append(
            dataframe["&-s_close"] > self.entry_prediction_threshold.value
        )
        
        # Condition 2: Model is confident (do_predict flag)
        conditions_long.append(dataframe["do_predict"] == 1)
        
        # Condition 3: Basic sanity check
        conditions_long.append(dataframe["volume"] > 0)
        
        # TODO: Add more entry conditions
        # - Trend filters (only enter in uptrend)
        # - Volatility filters (avoid high volatility)
        # - Volume confirmation
        # - Multiple timeframe confirmation
        # - Support/resistance levels
        
        # Apply all conditions
        if conditions_long:
            dataframe.loc[
                reduce(lambda x, y: x & y, conditions_long),
                'enter_long'
            ] = 1
        
        # Short entry (if enabled)
        if self.can_short:
            conditions_short = []
            
            # TODO: Implement short entry logic
            # conditions_short.append(
            #     dataframe["&-s_close"] < -self.entry_prediction_threshold.value
            # )
            # conditions_short.append(dataframe["do_predict"] == 1)
            
            if conditions_short:
                dataframe.loc[
                    reduce(lambda x, y: x & y, conditions_short),
                    'enter_short'
                ] = 1
        
        return dataframe
    
    
    # ==================== EXIT LOGIC ====================
    
    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Exit Signal Logic Using ML Predictions
        
        This method defines when to exit trades based on:
        - ML predictions turning negative/neutral
        - Stop loss conditions
        - Take profit conditions
        - Trailing exit logic
        
        Args:
            dataframe: Complete dataframe with predictions
            metadata: Pair metadata
        
        Returns:
            dataframe: With 'exit_long' (and 'exit_short' if enabled) columns
            
        TODO: Implement exit logic
        - Prediction-based exits
        - Profit target exits
        - Defensive exits
        - Time-based exits
        """
        
        # Long exit conditions
        conditions_exit_long = []
        
        # Condition 1: Prediction turns negative or neutral
        conditions_exit_long.append(
            dataframe["&-s_close"] < self.exit_prediction_threshold.value
        )
        
        # Condition 2: Model becomes uncertain
        # conditions_exit_long.append(dataframe["do_predict"] == 0)
        
        # TODO: Add more exit conditions
        # - Trailing stop with prediction
        # - Overbought indicators
        # - Profit target reached
        # - Time in trade limit
        # - Trend reversal signals
        
        # Apply exit conditions
        if conditions_exit_long:
            dataframe.loc[
                reduce(lambda x, y: x & y, conditions_exit_long),
                'exit_long'
            ] = 1
        
        # Short exit (if enabled)
        if self.can_short:
            conditions_exit_short = []
            
            # TODO: Implement short exit logic
            
            if conditions_exit_short:
                dataframe.loc[
                    reduce(lambda x, y: x & y, conditions_exit_short),
                    'exit_short'
                ] = 1
        
        return dataframe
    
    
    # ==================== CUSTOM METHODS ====================
    
    def custom_stoploss(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        after_fill: bool,
        **kwargs
    ) -> float | None:
        """
        Custom Stoploss Callback
        
        Uses pre-calculated stoploss indicator values from populate_indicators.
        Returns the stoploss as a percentage relative to current_rate.
        
        Returns:
            float: Stoploss percentage (e.g., -0.05 for -5%)
            None: Keep current stoploss unchanged
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        
        if len(dataframe) == 0:
            return None
            
        last_candle = dataframe.iloc[-1].squeeze()
        
        if "stoploss" not in last_candle or pd.isna(last_candle["stoploss"]):
            return None
        
        stoploss_price = last_candle.get("atr_stoploss", None)
        
        if stoploss_price is not None and not pd.isna(stoploss_price):
            if stoploss_price < current_rate:
                return stoploss_from_absolute(stoploss_price, current_rate, is_short=trade.is_short)
        
        return None
    
    
    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time,
        entry_tag: Optional[str],
        side: str,
        **kwargs
    ) -> bool:
        """
        Trade Entry Confirmation (Optional)
        
        Called right before placing an order.
        Can be used for final checks before entry.
        
        TODO: Implement final entry checks
        - Order book analysis
        - Spread checks
        - Exchange-specific conditions
        - Portfolio risk checks
        """
        # Allow all trades by default
        return True
    
    
    def confirm_trade_exit(
        self,
        pair: str,
        trade,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        exit_reason: str,
        current_time,
        **kwargs
    ) -> bool:
        """
        Trade Exit Confirmation (Optional)
        
        Called right before exiting a trade.
        Can prevent exit under certain conditions.
        
        TODO: Implement final exit checks
        - Prevent exit during high volatility
        - Ensure minimum profit
        - Check exit timing
        """
        # Allow all exits by default
        return True
    
    
    def custom_stake_amount(
        self,
        pair: str,
        current_time,
        current_rate: float,
        proposed_stake: float,
        min_stake: Optional[float],
        max_stake: float,
        leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs
    ) -> float:
        """
        Custom Position Sizing (Optional)
        
        Dynamically adjust position size based on:
        - Prediction confidence
        - Model uncertainty
        - Market conditions
        - Portfolio exposure
        
        TODO: Implement dynamic position sizing
        - Scale position with prediction strength
        - Reduce size during uncertainty
        - Kelly criterion
        - Risk parity
        """
        # Use default stake by default
        return proposed_stake


# Helper function for combining conditions
from functools import reduce
