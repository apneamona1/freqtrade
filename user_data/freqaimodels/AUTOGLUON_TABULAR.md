# AutoGluon Tabular FreqAI Models

Ported from `apneamona1/FreqAutoGluonTabular` via the byte-identical integrated
copy in `my-freqtrade/develop`.

## Included

- `AutoGluonRegressor.py` — FreqAI regression via `TabularPredictor`
- `AutoGluonClassifier.py` — FreqAI classification
- `AutoGluonMultilabelRegressor.py` — multiple price targets
- `autogluontabular/pipeline/` — data pipeline, sklearn adapter/generator,
  DBSCAN / Dissimilarity Index / One-Class SVM / ensemble outlier generators
- `autogluontabular/utils/` — config mapping, persistence, multilabel wrapper
- `../strategies/AG_ExampleStrategy.py`, `AG_AdvancedStrategy.py`,
  `AG_HampelRSIStrategy.py`

AWS SageMaker / `autogluon.cloud` wrappers are intentionally excluded. The
original cloud code remains in the archived source repo if ever needed.

## Install (opt-in)

```bash
pip install -r user_data/freqaimodels/requirements-freqai-autogluon.txt
```

Use a FreqAI strategy with `--freqaimodel AutoGluonRegressor` (or the classifier
/ multilabel variants).

## Compatibility status

- Syntax compilation verified on this workspace.
- FreqAI `BaseRegressionModel` / `BaseClassifierModel` import paths verified in
  `2026.11-dev`.
- **Runtime training against pandas 3.x / the workspace Python version is not
  yet verified** because AutoGluon is not installed here. Validate in an
  isolated environment before live use; if the dependency resolver cannot
  satisfy both AutoGluon and Freqtrade's pandas 3.x requirement, keep this
  branch parked rather than downgrading the ground-truth core.

Source: https://github.com/apneamona1/FreqAutoGluonTabular
