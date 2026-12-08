"""
Visualization tool for supertrend_roi indicators
Run standalone: python user_data/indicators/supertrend_roi/visualize.py
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from indicators.supertrend_roi import custom_stoploss, custom_buy_price, supertrend_bands


def generate_fake_ohlc(days: int = 100, start_price: float = 100.0, volatility: float = 0.02) -> pd.DataFrame:
    """Generate fake OHLC data with realistic price movements"""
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
    open_price = low + (high - low) * np.random.rand(days)
    
    for i in range(days):
        if low[i] > close[i]:
            low[i] = close[i] * 0.995
        if high[i] < close[i]:
            high[i] = close[i] * 1.005
    
    df = pd.DataFrame({
        'date': dates,
        'open': open_price,
        'high': high,
        'low': low,
        'close': close
    })
    df.set_index('date', inplace=True)
    
    return df


def create_visualization(df: pd.DataFrame, period: int = 10, multiplier: float = 3, 
                         output_path: str = None):
    """Create a multi-panel chart showing the indicators"""
    stoploss_df = custom_stoploss(df, period=period, multiplier=multiplier)
    buy_price_df = custom_buy_price(df, period=period, multiplier=multiplier)
    bands_df = supertrend_bands(df, period=period, multiplier=multiplier)
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    fig.suptitle('Supertrend Stops Indicators (Numba Optimized)', fontsize=14, fontweight='bold')
    
    ax1 = axes[0]
    ax1.plot(df.index, df['close'], label='Close Price', color='black', linewidth=1.5)
    ax1.plot(df.index, bands_df['lower_band'], label='Lower Band (trails UP)', color='green', linewidth=1.5, linestyle='--')
    ax1.plot(df.index, bands_df['upper_band'], label='Upper Band (trails DOWN)', color='red', linewidth=1.5, linestyle='--')
    ax1.fill_between(df.index, bands_df['lower_band'], bands_df['upper_band'], alpha=0.1, color='blue')
    ax1.set_ylabel('Price')
    ax1.set_title('Original Supertrend Bands')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    ax2.plot(df.index, df['close'], label='Close Price', color='black', linewidth=1.5)
    ax2.plot(df.index, stoploss_df['stoploss'], label='Trailing Stoploss', color='red', linewidth=2)
    ax2.fill_between(df.index, stoploss_df['stoploss'], df['close'], 
                     where=(df['close'] > stoploss_df['stoploss']), 
                     alpha=0.3, color='green', label='Protected Profit')
    ax2.set_ylabel('Price')
    ax2.set_title('Custom Stoploss (Lower Band Logic) - Trails UP, resets on breach')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[2]
    ax3.plot(df.index, df['close'], label='Close Price', color='black', linewidth=1.5)
    ax3.plot(df.index, buy_price_df['buy_price'], label='Buy Target Price', color='blue', linewidth=2)
    ax3.fill_between(df.index, df['close'], buy_price_df['buy_price'], 
                     where=(df['close'] < buy_price_df['buy_price']), 
                     alpha=0.3, color='blue', label='Buy Zone')
    ax3.set_ylabel('Price')
    ax3.set_title('Custom Buy Price (Upper Band Logic Inverted) - Trails DOWN, hunting for dips')
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.3)
    
    plt.xlabel('Date')
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Chart saved to '{output_path}'")
    else:
        plt.show()
    
    plt.close()


if __name__ == "__main__":
    print("Generating fake OHLC data...")
    df = generate_fake_ohlc(days=100, start_price=100.0, volatility=0.025)
    
    print("Creating visualization...")
    output = os.path.join(os.path.dirname(__file__), 'indicators_chart.png')
    create_visualization(df, period=10, multiplier=2, output_path=output)
    
    print("Done!")
