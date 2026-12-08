# Supertrend ROI

Numba-optimized trading indicators based on Supertrend logic for Freqtrade.

## Installation

1. Copy `supertrend_roi/` folder to `user_data/indicators/`
2. Ensure `numba` is installed: `pip install numba`

## Indicators

### `custom_stoploss(dataframe, period, multiplier, hardstop, column)`
Trailing stop-loss that ratchets UP with gains, resets when breached.

| Parameter | Default | Description |
|-----------|---------|-------------|
| period | 10 | ATR period |
| multiplier | 3 | ATR multiplier |
| hardstop | -0.06 | Floor (6% below column) |
| column | "low" | Reference for hardstop |

### `custom_buy_price(dataframe, period, multiplier, hardcap, column)`
Buy target that ratchets DOWN hunting dips, resets on breakout.

| Parameter | Default | Description |
|-----------|---------|-------------|
| period | 10 | ATR period |
| multiplier | 3 | ATR multiplier |
| hardcap | 0.06 | Ceiling (6% above column) |
| column | "high" | Reference for hardcap |

### `supertrend_bands(dataframe, period, multiplier)`
Standard Supertrend upper/lower bands.

## Usage in Strategy

```python
from indicators.supertrend_roi import custom_stoploss, custom_buy_price

class MyStrategy(IStrategy):
    def populate_indicators(self, dataframe, metadata):
        # Trailing stoploss
        stoploss_df = custom_stoploss(dataframe, period=10, multiplier=3)
        dataframe['trailing_stop'] = stoploss_df['stoploss']
        
        # Buy price target
        buy_df = custom_buy_price(dataframe, period=10, multiplier=2)
        dataframe['buy_target'] = buy_df['buy_price']
        
        return dataframe
```

## Performance
- ~0.2-0.3 ms per indicator call with 10,000 rows
- Numba JIT compiled with caching

## Version
1.0.0
