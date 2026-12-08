# Consolidated Freqtrade Apps

This branch is the consolidated `user_data/` superset from
`apneamona1/my-freqtrade` (custom commits Dec 2025–Jan 2026) and its related
Replit backup repos, rebuilt on top of current `apneamona1/freqtrade` ground truth
(`2026.11-dev`). The stale `2025.12-dev` fork core is intentionally excluded.

## App branches

Each app is independently available from `develop` and can be worked on alone:

| Branch | Contents |
|---|---|
| `app/robustmad` | Robust MAD/Sn/Qn/Hampel indicators |
| `app/ehlerstrendline` | Ehlers Instantaneous Trendline + strategy |
| `app/supertrendidea` | Supertrend indicators + stop strategy |
| `app/freqtraderecorder` | Canonical orderbook collector plugin |
| `app/orderbookpredictor` | Orderbook features, sklearn ML, prediction strategy |
| `app/freqautogluontabular` | Local AutoGluon Tabular FreqAI models + strategies |
| `app/freqautogluonmultimodal` | Local AutoGluon Multimodal FreqAI models |
| `app/h2omlintegration` | Opt-in H2O AutoML FreqAI models |
| `app/predictive-freqai-rsi-strategy` | Predicted-RSI + dynamic stoploss |
| `app/sklearnautogluon` | Standalone feature-generator experiments |
| `app/my-freqtrade` | This consolidated superset |
| `app/freqtrade-connect` | Documentation-only archive pointer (no code in source) |

## Structure

- `indicators/` — `itrend`, `robust_stats`, `supertrend_roi`, `dynamic_stoploss`,
  `custom_indicators.py`
- `strategies/` — 8 original strategies plus `PredictiveRSIStrategy`
- `custom_plugins/orderbook_collector/` — canonical collector (SQLite default,
  PostgreSQL opt-in)
- `orderbook_ml/` — feature engineering and sklearn training/prediction
- `freqaimodels/` — AutoGluon Tabular, AutoGluon Multimodal and H2O custom models
- `ft_autogluon_generators/` — standalone generator experiments

## Dependency policy

Heavy integrations are opt-in through their `requirements-freqai-*.txt` files.
Nothing here downgrades or replaces the ground-truth Freqtrade core. AutoGluon,
H2O/Java and torch/multimodal runtime compatibility still needs isolated
validation; syntax compilation is verified, full training/backtests are not.

Canonical deduplication:
- Orderbook collection lives only in `custom_plugins/orderbook_collector/`.
- Hampel/robust statistics live in `indicators/robust_stats/`.
- Runtime AutoGluon generators live in `freqaimodels/autogluontabular/pipeline/`.
- AWS SageMaker/cloud wrappers are excluded from the consolidated branch.

Original source repos should be archived read-only after their corresponding
branches are verified; no source repo needs to be deleted.
