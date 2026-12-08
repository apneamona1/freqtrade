# Consolidation note — SklearnAutogluon

This branch preserves the standalone sklearn/AutoGluon feature-generator work
from `apneamona1/SklearnAutogluon` via `my-freqtrade/develop` so it can be worked
on independently.

These are AutoGluon `AbstractFeatureGenerator` experiments (PCA/polynomial/
quantile transforms, DBSCAN, One-Class SVM, dissimilarity and voting outlier
features), with demos and tests. They are **not wired to a FreqAI strategy** and
are not core Freqtrade dependencies.

The functionally integrated copies under `freqaimodels/autogluontabular/pipeline/`
on `app/freqautogluontabular` are the canonical runtime location. Keep changes
here synchronized deliberately rather than letting the two copies diverge; if
this experimental workspace is no longer needed, this branch can be retired
without affecting the Tabular integration.

Syntax compilation verified. AutoGluon-dependent tests were not run because
AutoGluon is not installed in this workspace.

Source: https://github.com/apneamona1/SklearnAutogluon
