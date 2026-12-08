# Predictive FreqAI RSI Strategy

Ported from `apneamona1/Predictive-FreqAI-RSI-Strategy`.

## Included

- `predicted_rsi.py` — RSI computed from FreqAI-predicted future closes, with
  Hampel outlier peaks (`do_predict` gating avoids invalid predictions)
- `stoploss.py` — ATR-based dynamic trailing stoploss
- `../robust_stats/` — canonical RobustMAD estimators used by the Hampel adapter
- `../../strategies/PredictiveRSIStrategy.py` — FreqAI strategy
- `../../config_dynamic_stoploss.json` — example config restored from
  `my-freqtrade/develop` (it was referenced but missing in the standalone repo)

## Modernization / cleanup

- Removed the obsolete `freqtrade.vendor.indicators` fallback; imports now resolve
  `user_data/indicators/` explicitly.
- Removed unused standalone requirements for `tsfresh`, `tsflex`, `tsfel` and
  `catboost`: the strategy's rolling features are implemented natively in pandas
  and do not import those packages.
- Hampel detection delegates to the canonical `robust_stats.hampel_identifier`
  instead of maintaining a second implementation.
- `freqtrade.persistence.Trade` is retained deliberately: it remains a valid
  import in Freqtrade `2026.11-dev`.

Syntax compilation is verified. Full FreqAI training/backtesting requires market
data and a configured model and has not been run in this environment.

Source: https://github.com/apneamona1/Predictive-FreqAI-RSI-Strategy
