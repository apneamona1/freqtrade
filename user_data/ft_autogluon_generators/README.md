# AutoGluon Feature Generators for Freqtrade/FreqAI

Production-ready AutoGluon Feature Generators for advanced feature engineering, data transformation, and outlier detection. Designed for seamless integration with Freqtrade's FreqAI machine learning framework.

## Overview

This package provides **five** specialized feature generators:

| Generator | Description | Use Case |
|-----------|-------------|----------|
| `SklearnFeatureGenerator` | Scikit-learn transformations | Feature engineering, PCA, polynomial features |
| `DissimilarityIndexFeatureGenerator` | Distance-based outlier detection | Measure deviation from training distribution |
| `DBSCANFeatureGenerator` | Density-based outlier detection | Multi-modal data, cluster-based analysis |
| `SVMFeatureGenerator` | One-Class SVM outlier detection | Well-separated data, continuous scores |
| `EnsembleOutlierGenerator` | Ensemble voting mechanism | Robust outlier detection on unseen data |

## Quick Start

### Installation

1. Download this folder and place in Freqtrade's `user_data/`:
   ```
   freqtrade/user_data/ft_autogluon_generators/
   ```

2. Install dependencies:
   ```bash
   pip install -r user_data/ft_autogluon_generators/requirements.txt
   ```

### Basic Usage

```python
import sys
sys.path.insert(0, 'user_data')

from ft_autogluon_generators import (
    EnsembleOutlierGenerator,
    SklearnFeatureGenerator,
)

# Ensemble outlier detection
ensemble = EnsembleOutlierGenerator(
    voting_strategy='majority',
    use_svm=True,
    use_dbscan=True,
    use_di=True
)

# Feature engineering
sklearn_gen = SklearnFeatureGenerator(
    enable_pca=True,
    pca_n_components=0.95,
    enable_power_transform=True
)
```

### With AutoGluon TabularPredictor

```python
from autogluon.tabular import TabularPredictor
from ft_autogluon_generators import EnsembleOutlierGenerator

ensemble = EnsembleOutlierGenerator(voting_strategy='majority')

predictor = TabularPredictor(label='target').fit(
    train_data=train_df,
    feature_generator=ensemble
)

# Predictions automatically use ensemble on new data
predictions = predictor.predict(test_df)
```

## Voting Strategies (Ensemble)

| Strategy | Description |
|----------|-------------|
| `majority` | ≥50% of detectors agree (default, balanced) |
| `unanimous` | ALL detectors agree (very strict) |
| `any` | ANY detector flags it (very sensitive) |
| `threshold` | ≥N detectors agree (configurable) |
| `weighted` | Weighted voting with custom weights |

## Generated Features (Ensemble)

| Feature | Description |
|---------|-------------|
| `ensemble_is_outlier` | Binary flag from voting |
| `ensemble_outlier_count` | Number of detectors that flagged (0-3) |
| `ensemble_outlier_score` | Proportion flagged (0.0-1.0) |
| `svm_is_outlier` | Individual SVM prediction |
| `dbscan_is_outlier` | Individual DBSCAN prediction |
| `di_is_outlier` | Individual DI prediction |

## Package Structure

```
ft_autogluon_generators/
├── __init__.py              # Package exports
├── generators/              # Core generator implementations
│   ├── sklearn_feature_generator.py
│   ├── dissimilarity_index_generator.py
│   ├── dbscan_feature_generator.py
│   ├── svm_feature_generator.py
│   └── ensemble_outlier_generator.py
├── examples/                # Demo scripts
├── tests/                   # Verification tests
├── requirements.txt         # Dependencies
├── INTEGRATION.md          # Freqtrade integration guide
└── README.md               # This file
```

## Documentation

- **[INTEGRATION.md](./INTEGRATION.md)**: Full Freqtrade/FreqAI integration guide
- **[examples/](./examples/)**: Comprehensive demo scripts for each generator

## Naming Convention

This package uses the `ft_` prefix to avoid naming collisions when merging multiple apps:
- `ft_autogluon_generators/` (this package)
- `ft_other_app/` (future apps)

## License

MIT License - Free to use, modify, and distribute.

## References

- [AutoGluon Documentation](https://auto.gluon.ai/)
- [Freqtrade FreqAI](https://www.freqtrade.io/en/stable/freqai/)
- [Datasieve Library](https://github.com/emergentmethods/datasieve)
