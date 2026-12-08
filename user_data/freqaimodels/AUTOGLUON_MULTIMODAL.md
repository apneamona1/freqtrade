# AutoGluon Multimodal FreqAI Models

Ported from the **packaged/fixed** `my-freqtrade/develop` copy of
`apneamona1/FreqAutogluonMultiModal` (the standalone Replit snapshot has broken
non-package imports and was not used).

## Included

- Local `AutoGluonMultimodalRegressor` and `AutoGluonMultimodalClassifier`
  entrypoints for FreqAI discovery
- `ag_multimodal/models/` — `MultiModalPredictor` implementations
- `ag_multimodal/pipeline/` — tabular/text/image preprocessing + fusion
- `ag_multimodal/utils/` — config mapping and local model persistence
- `ag_multimodal/examples/` — local example configs
- `ag_multimodal/tests/` — mocked unit tests

AWS SageMaker, `autogluon.cloud`, boto3 credential helpers, cloud configs and
cloud tests are intentionally excluded. No text/image data-ingestion strategy
exists yet; this branch is the model integration only.

## Install (opt-in, heavy)

```bash
pip install -r user_data/freqaimodels/requirements-freqai-autogluon-multimodal.txt
```

## Compatibility status

- Syntax compilation verified on this workspace.
- Package imports fixed (`ag_multimodal.models`) and entrypoint `sys.path`
  bootstrapping added for FreqAI's top-level model loading.
- **Runtime training is not verified**: torch/transformers/timm/AutoGluon are not
  installed here, and compatibility with Freqtrade's pandas 3.x / current Python
  must be validated in an isolated environment before live use. Park the branch
  if dependencies conflict; do not downgrade the ground-truth core.

Source: https://github.com/apneamona1/FreqAutogluonMultiModal
