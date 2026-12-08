# AutoGluon Multimodal App - Freqtrade Integration Guide

## Quick Start

### 1. Download and Extract

Download this app as a zip file and extract it into your Freqtrade's `user_data/freqaimodels/` directory:

```bash
cd /path/to/freqtrade/user_data
unzip ag_multimodal.zip
```

After extraction, your directory structure should look like:
```
freqtrade/
└── user_data/
    └── freqaimodels/
        ├── ag_multimodal/      # The app package
        │   ├── models/
        │   ├── cloud/
        │   ├── pipeline/
        │   ├── utils/
        │   ├── tests/
        │   ├── scripts/
        │   ├── examples/
        │   └── requirements.txt
        ├── AutoGluonMultimodalRegressor.py    # Entrypoint wrapper
        ├── AutoGluonMultimodalClassifier.py   # Entrypoint wrapper
        ├── AutoGluonMultimodalCloudRegressor.py
        └── AutoGluonMultimodalCloudClassifier.py
```

### 2. Install Dependencies

```bash
cd user_data/freqaimodels/ag_multimodal/scripts
./install.sh           # For local GPU training
# OR
./install.sh --cloud   # For AWS SageMaker training
```

### 3. Configure FreqAI

Add to your `config.json`:

```json
{
  "freqai": {
    "enabled": true,
    "identifier": "multimodal_v1",
    "autogluon_multimodal_parameters": {
      "time_limit": 600,
      "presets": "medium_quality",
      "modality_columns": {
        "text": ["news_headline"],
        "image": ["chart_path"],
        "tabular": ["rsi", "macd", "volume"]
      }
    }
  }
}
```

### 4. Run with FreqAI

```bash
freqtrade trade \
  --strategy YourStrategy \
  --config config.json \
  --freqaimodel AutoGluonMultimodalRegressor
```

## Available Models

| Model | Use Case |
|-------|----------|
| `AutoGluonMultimodalRegressor` | Price prediction (local GPU) |
| `AutoGluonMultimodalClassifier` | Direction prediction (local GPU) |
| `AutoGluonMultimodalCloudRegressor` | Price prediction (AWS SageMaker) |
| `AutoGluonMultimodalCloudClassifier` | Direction prediction (AWS SageMaker) |

## Cloud Mode Setup (AWS SageMaker)

1. Set AWS credentials:
```bash
export AWS_ACCESS_KEY_ID=your_key
export AWS_SECRET_ACCESS_KEY=your_secret
export AWS_DEFAULT_REGION=us-east-1
```

2. Add cloud configuration:
```json
{
  "freqai": {
    "autogluon_multimodal_parameters": {
      "cloud_output_path": "s3://your-bucket/autogluon-models",
      "instance_type": "ml.p3.2xlarge",
      "continual_learning": true
    }
  }
}
```

## Continual Learning

Enable incremental model updates:

```json
{
  "freqai": {
    "model_training_parameters": {
      "continual_learning": true
    }
  }
}
```

## Testing the Installation

```bash
cd user_data/freqaimodels/ag_multimodal
python tests/test_multimodal_integration.py
python tests/test_continual_learning.py
python tests/test_cloud_integration.py
```

## Namespace Isolation

This app uses the `ag_multimodal` namespace to avoid conflicts with other FreqAI apps. All internal imports use relative paths within this package.

## For Developers

After integration, continue development by:

1. Edit files in `ag_multimodal/`
2. Run tests from the app directory
3. The entrypoint wrappers in `freqaimodels/` automatically load from the package

## Support

See `ag_multimodal/examples/` for complete configuration examples.
