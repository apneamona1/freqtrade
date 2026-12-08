# Orderbook ML (OrderbookPredictor)

Ported from `apneamona1/OrderbookPredictor` via `my-freqtrade/develop`.

## Scope on this branch

- `features.py` — spread, mid-price, volume/depth imbalance features
- `trainer.py` — sklearn RandomForest/GradientBoosting/linear trainers
- `predictor.py` — prediction facade
- `database.py`, `data_io.py`, `config.py` — storage, export, validated config
- `../strategies/OrderbookMLStrategy.py` — example strategy

The duplicate `collector.py` is intentionally **not** ported. Use the canonical
collector from `app/freqtraderecorder` (`user_data/custom_plugins/orderbook_collector/`).

## Modernization applied

- pandas 3.0: `fillna(method='ffill'/'bfill')` → `.ffill()` / `.bfill()`
- SQLAlchemy 2: `declarative_base` imported from `sqlalchemy.orm`
- timezone-aware UTC timestamps replace `datetime.utcnow()`
- `populate_indicators` no longer performs live predictions/network I/O;
  `bot_loop_start` refreshes a prediction cache instead

## Dependencies

```bash
pip install scikit-learn sqlalchemy jsonschema
```

The standalone sklearn trainer remains for now. Re-expressing it as FreqAI
`BaseRegressionModel`/`BaseClassifierModel` subclasses is future work; this
branch preserves the source functionality while fixing current-platform breakage.

Source: https://github.com/apneamona1/OrderbookPredictor
