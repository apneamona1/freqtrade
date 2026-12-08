"""
Test suite for supertrend_roi indicators
Run with: python -m pytest user_data/indicators/supertrend_roi/test_indicators.py -v
Or standalone: python user_data/indicators/supertrend_roi/test_indicators.py
"""
import pandas as pd
import numpy as np
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from indicators.supertrend_roi import custom_stoploss, custom_buy_price, supertrend_bands, calculate_atr


def generate_test_data(days: int = 100, start_price: float = 100.0, volatility: float = 0.02) -> pd.DataFrame:
    """Generate fake OHLCV data for testing"""
    np.random.seed(42)
    
    dates = pd.date_range(start='2024-01-01', periods=days, freq='D')
    
    close_prices = [start_price]
    for i in range(1, days):
        trend = 0.001 * np.sin(i / 20)
        noise = np.random.randn() * volatility
        change = trend + noise
        new_price = close_prices[-1] * (1 + change)
        close_prices.append(new_price)
    
    close = np.array(close_prices)
    high = close * (1 + np.abs(np.random.randn(days) * volatility * 0.5))
    low = close * (1 - np.abs(np.random.randn(days) * volatility * 0.5))
    
    for i in range(days):
        if low[i] > close[i]:
            low[i] = close[i] * 0.995
        if high[i] < close[i]:
            high[i] = close[i] * 1.005
    
    open_price = low + (high - low) * np.random.rand(days)
    volume = np.random.randint(1000, 10000, days).astype(float)
    
    df = pd.DataFrame({
        'date': dates,
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    })
    df.set_index('date', inplace=True)
    
    return df


def test_custom_stoploss():
    """Test custom_stoploss function"""
    df = generate_test_data(100)
    result = custom_stoploss(df, period=10, multiplier=3)
    
    assert 'stoploss' in result.columns, "Should have 'stoploss' column"
    assert len(result) == len(df), "Should have same length as input"
    assert not result['stoploss'].isna().all(), "Should have non-NaN values"
    assert result['stoploss'].iloc[20:].mean() > 0, "Should have positive values after warmup"
    
    print("test_custom_stoploss: PASSED")


def test_custom_buy_price():
    """Test custom_buy_price function"""
    df = generate_test_data(100)
    result = custom_buy_price(df, period=10, multiplier=3)
    
    assert 'buy_price' in result.columns, "Should have 'buy_price' column"
    assert len(result) == len(df), "Should have same length as input"
    assert not result['buy_price'].isna().all(), "Should have non-NaN values"
    
    print("test_custom_buy_price: PASSED")


def test_supertrend_bands():
    """Test supertrend_bands function"""
    df = generate_test_data(100)
    result = supertrend_bands(df, period=10, multiplier=3)
    
    assert 'upper_band' in result.columns, "Should have 'upper_band' column"
    assert 'lower_band' in result.columns, "Should have 'lower_band' column"
    assert len(result) == len(df), "Should have same length as input"
    
    print("test_supertrend_bands: PASSED")


def test_performance():
    """Benchmark indicator performance"""
    df = generate_test_data(10000)
    iterations = 50
    
    _ = custom_stoploss(df)
    _ = custom_buy_price(df)
    _ = supertrend_bands(df)
    
    start = time.perf_counter()
    for _ in range(iterations):
        _ = custom_stoploss(df)
    stoploss_time = (time.perf_counter() - start) / iterations * 1000
    
    start = time.perf_counter()
    for _ in range(iterations):
        _ = custom_buy_price(df)
    buy_time = (time.perf_counter() - start) / iterations * 1000
    
    start = time.perf_counter()
    for _ in range(iterations):
        _ = supertrend_bands(df)
    bands_time = (time.perf_counter() - start) / iterations * 1000
    
    print(f"\nPerformance (10,000 rows, avg of {iterations} runs):")
    print(f"  custom_stoploss:  {stoploss_time:.3f} ms")
    print(f"  custom_buy_price: {buy_time:.3f} ms")
    print(f"  supertrend_bands: {bands_time:.3f} ms")
    
    assert stoploss_time < 5, "custom_stoploss should be under 5ms"
    assert buy_time < 5, "custom_buy_price should be under 5ms"
    assert bands_time < 5, "supertrend_bands should be under 5ms"
    
    print("test_performance: PASSED")


def run_all_tests():
    """Run all tests"""
    print("=" * 60)
    print("Running Supertrend Stops Tests")
    print("=" * 60)
    
    test_custom_stoploss()
    test_custom_buy_price()
    test_supertrend_bands()
    test_performance()
    
    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
