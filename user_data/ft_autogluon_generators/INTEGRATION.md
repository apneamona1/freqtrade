# Freqtrade/FreqAI Integration Guide

This guide explains how to integrate the AutoGluon Feature Generators into your Freqtrade installation.

## Quick Installation

### Method 1: Download and Unzip (Recommended)

1. **Download** this folder as a ZIP from your Replit project
2. **Unzip** into your Freqtrade `user_data/` directory:
   ```
   user_data/
   └── ft_autogluon_generators/
       ├── __init__.py
       ├── generators/
       │   ├── __init__.py
       │   ├── sklearn_feature_generator.py
       │   ├── dissimilarity_index_generator.py
       │   ├── dbscan_feature_generator.py
       │   ├── svm_feature_generator.py
       │   └── ensemble_outlier_generator.py
       ├── examples/
       ├── tests/
       ├── requirements.txt
       └── INTEGRATION.md
   ```

3. **Install dependencies**:
   ```bash
   pip install -r user_data/ft_autogluon_generators/requirements.txt
   ```

### Method 2: Git Clone (Advanced)

```bash
cd /path/to/freqtrade/user_data
git clone https://github.com/your-username/ft_autogluon_generators.git
pip install -r ft_autogluon_generators/requirements.txt
```

## Usage in FreqAI Strategy

### Basic Import

```python
# In your FreqAI strategy file
import sys
sys.path.insert(0, 'user_data')

from ft_autogluon_generators import (
    EnsembleOutlierGenerator,
    SklearnFeatureGenerator,
    DissimilarityIndexFeatureGenerator,
    DBSCANFeatureGenerator,
    SVMFeatureGenerator,
)
```

### With FreqAI

```python
from freqtrade.freqai.base_models.BaseRegressionModel import BaseRegressionModel
from autogluon.tabular import TabularPredictor
from ft_autogluon_generators import EnsembleOutlierGenerator

class MyFreqAIModel(BaseRegressionModel):
    def fit(self, data_dictionary, dk):
        # Create ensemble outlier detector
        ensemble = EnsembleOutlierGenerator(
            voting_strategy='majority',
            use_svm=True,
            use_dbscan=True,
            use_di=True
        )
        
        # Use with AutoGluon TabularPredictor
        predictor = TabularPredictor(
            label=dk.label,
            path=dk.data_path
        ).fit(
            train_data=data_dictionary['train_features'],
            feature_generator=ensemble
        )
        
        return predictor
```

### Standalone Usage

```python
from ft_autogluon_generators import EnsembleOutlierGenerator
import pandas as pd

# Create ensemble detector
ensemble = EnsembleOutlierGenerator(
    voting_strategy='majority',
    svm_params={'nu': 0.1},
    dbscan_params={'min_samples': 5},
    di_params={'di_threshold': 1.0}
)

# Fit on training data
X_train_transformed, _ = ensemble._fit_transform(X_train, y_train)

# Apply to new data (unseen)
X_test_transformed, _ = ensemble._transform(X_test)

# Check outlier predictions
print(f"Outliers in test: {X_test_transformed['ensemble_is_outlier'].sum()}")
print(f"Detector agreement: {X_test_transformed['ensemble_outlier_count'].value_counts()}")
```

## Available Generators

### 1. EnsembleOutlierGenerator (Recommended)
Combines SVM, DBSCAN, and DissimilarityIndex with voting mechanisms.

```python
from ft_autogluon_generators import EnsembleOutlierGenerator

# Voting strategies: 'majority', 'unanimous', 'any', 'threshold', 'weighted'
ensemble = EnsembleOutlierGenerator(
    voting_strategy='majority',
    use_svm=True,
    use_dbscan=True,
    use_di=True
)
```

### 2. SklearnFeatureGenerator
Advanced feature engineering with scikit-learn.

```python
from ft_autogluon_generators import SklearnFeatureGenerator

generator = SklearnFeatureGenerator(
    enable_polynomial=True,
    polynomial_degree=2,
    enable_pca=True,
    pca_n_components=0.95,
    enable_power_transform=True
)
```

### 3. DissimilarityIndexFeatureGenerator
Distance-based outlier detection (from Datasieve).

```python
from ft_autogluon_generators import DissimilarityIndexFeatureGenerator

di_generator = DissimilarityIndexFeatureGenerator(
    mode='add_feature',  # or 'flag_outliers', 'remove_outliers'
    di_threshold=1.0,
    distance_metric='euclidean'
)
```

### 4. DBSCANFeatureGenerator
Density-based outlier detection using DBSCAN clustering.

```python
from ft_autogluon_generators import DBSCANFeatureGenerator

dbscan_generator = DBSCANFeatureGenerator(
    mode='add_feature',
    feature_type='is_outlier',  # or 'cluster_id'
    auto_epsilon=True
)
```

### 5. SVMFeatureGenerator
One-Class SVM outlier detection.

```python
from ft_autogluon_generators import SVMFeatureGenerator

svm_generator = SVMFeatureGenerator(
    mode='add_feature',
    feature_type='decision_score',  # or 'is_outlier'
    nu=0.1
)
```

## Generated Features

### Ensemble Features
| Feature | Description |
|---------|-------------|
| `ensemble_is_outlier` | Binary flag based on voting strategy |
| `ensemble_outlier_count` | Number of detectors that flagged (0-3) |
| `ensemble_outlier_score` | Proportion flagged (0.0-1.0) |
| `svm_is_outlier` | Individual SVM prediction |
| `dbscan_is_outlier` | Individual DBSCAN prediction |
| `di_is_outlier` | Individual DI prediction |

### Voting Strategies
| Strategy | Description | Use Case |
|----------|-------------|----------|
| `majority` | ≥50% agree | Balanced, default |
| `unanimous` | ALL agree | Very strict |
| `any` | ANY flags | Very sensitive |
| `threshold` | ≥N agree | Flexible |
| `weighted` | Weighted vote | Prioritize reliable detectors |

## Directory Structure After Installation

```
freqtrade/
├── user_data/
│   ├── strategies/
│   │   └── my_freqai_strategy.py
│   ├── ft_autogluon_generators/    # <-- This package
│   │   ├── __init__.py
│   │   ├── generators/
│   │   ├── examples/
│   │   ├── tests/
│   │   └── requirements.txt
│   ├── freqaimodels/
│   │   └── my_freqai_model.py
│   └── config.json
├── freqtrade/
└── ...
```

## Troubleshooting

### Import Error
If you get an import error, make sure:
1. The `ft_autogluon_generators/` folder is in `user_data/`
2. Add `user_data` to Python path:
   ```python
   import sys
   sys.path.insert(0, 'user_data')
   ```

### Missing Dependencies
```bash
pip install autogluon-tabular datasieve scikit-learn numpy pandas
```

### AutoGluon Version Compatibility
This package requires AutoGluon >= 1.0.0. Check your version:
```python
import autogluon
print(autogluon.__version__)
```

## Future Apps

This package uses the `ft_` prefix to avoid naming collisions. Future apps should follow the same pattern:
- `ft_autogluon_generators/` (this package)
- `ft_other_app/`
- `ft_another_app/`

This ensures clean separation and prevents import conflicts.

## Support

For issues or questions, refer to:
- AutoGluon documentation: https://auto.gluon.ai/
- Freqtrade FreqAI documentation: https://www.freqtrade.io/en/stable/freqai/
- Datasieve library: https://github.com/emergentmethods/datasieve
