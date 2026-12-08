# H2O AutoML Integration for FreqAI

A comprehensive integration of H2O's AutoML with FreqTrade's FreqAI framework.

## Project Structure

This project root = FreqTrade's `user_data/` directory.

```
.                              ← This is user_data/
├── freqaimodels/              ← FreqAI custom models
│   ├── H2ORegressor.py
│   ├── H2OClassifier.py
│   └── h2oautoml/             ← Supporting module
├── examples/                  ← Config examples
├── tests/                     ← Test suite
└── README.md
```

## Quick Start

### 1. Merge into FreqTrade

Copy this entire folder's contents into your FreqTrade's `user_data/`:

```bash
cp -r * /path/to/freqtrade/user_data/
```

Or download as ZIP and extract to `user_data/`.

### 2. Install Dependencies

```bash
pip install h2o>=3.42.0
```

### 3. Verify Java

```bash
java -version   # Requires JRE 8+
```

### 4. Use in Your Strategy

```python
# In your strategy config
{
  "freqai": {
    "enabled": true,
    "model": "H2ORegressor",
    "h2o_automl_parameters": {
      "max_runtime_secs": 600,
      "max_models": 20
    }
  }
}
```

## Configuration

### Regression

```json
{
  "freqai": {
    "h2o_automl_parameters": {
      "max_runtime_secs": 600,
      "max_models": 20,
      "nfolds": 5,
      "stopping_metric": "RMSE",
      "include_algos": ["GBM", "XGBoost", "StackedEnsemble"],
      "h2o_init_params": {
        "max_mem_size": "4G",
        "nthreads": -1
      }
    }
  }
}
```

### Classification

```json
{
  "freqai": {
    "h2o_automl_parameters": {
      "stopping_metric": "AUC",
      "sort_metric": "AUC"
    }
  }
}
```

See `examples/` for complete configuration files.

## Available Algorithms

| Algorithm | Description |
|-----------|-------------|
| GLM | Generalized Linear Model |
| GBM | Gradient Boosting Machine |
| DRF | Distributed Random Forest |
| XGBoost | Extreme Gradient Boosting |
| DeepLearning | Neural Networks |
| StackedEnsemble | Meta-learning Ensemble |

## Multiple Apps

This structure supports multiple FreqAI integrations:

```
freqaimodels/
├── H2ORegressor.py        # H2O
├── h2oautoml/
├── AutoGluonRegressor.py  # AutoGluon (future)
├── autogluontabular/
└── ...
```

## Development

### Validate Structure

```bash
python demo_validation.py
```

### Run Tests

```bash
pytest tests/ -v
```

## Requirements

- Python 3.8+
- Java JRE 8+
- H2O 3.42.0+
- FreqTrade 2023.x+
