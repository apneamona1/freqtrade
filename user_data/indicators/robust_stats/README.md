# Robust Statistics Indicators (RobustMAD)

Ported from `apneamona1/RobustMAD` (Replit backup, 2026-11-18) and `my-freqtrade/user_data/indicators/robust_stats/`.

## What this is

Robust scale estimators for financial time series:
- **MAD** — Median Absolute Deviation
- **Sn** — Sn scale estimator (Rousseeuw & Croux)
- **Qn** — Qn scale estimator (more efficient than Sn)
- **Double MAD** — Asymmetric outlier detection (separate upper/lower tails)
- **Hampel identifier** — Outlier detection via median + MAD

All Numba-JIT compiled for performance.

## Dependencies

```bash
pip install numba>=0.62 scipy
```

Not in core freqtrade requirements — opt-in.

## Usage in strategies

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from indicators.robust_stats import detect_price_outliers, hampel_identifier

def populate_indicators(self, dataframe, metadata):
    dataframe = detect_price_outliers(dataframe, window=21)
    # or use raw estimators:
    # dataframe['hampel_flags'] = hampel_identifier(dataframe['close'].values)
    return dataframe
```

## Files

- `estimators.py` — Core robust statistics (MAD, Sn, Qn, Hampel, Harrell-Davis quantile)
- `freqtrade_helper.py` — Freqtrade DataFrame adapters (`detect_price_outliers`, `detect_volume_outliers`, etc.)

## Verification

```bash
python -m py_compile user_data/indicators/robust_stats/estimators.py user_data/indicators/robust_stats/freqtrade_helper.py
```

Source repo: https://github.com/apneamona1/RobustMAD (archived after consolidation)
