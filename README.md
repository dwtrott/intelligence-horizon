# Intelligence Horizon

Forecast emerging AI capabilities from predictive loss and prerequisite skills.

## Hypothesis
A model using held-out cross-entropy and prerequisite capability scores predicts future mathematical reasoning performance better than loss-only and loss-plus-compute baselines.

## First experiment
Use public Pythia checkpoints and existing evaluations where available. Record checkpoint, model family, training compute, corpus, tokenizer, loss and evaluation protocol. Use common held-out bits per byte for cross-tokenizer comparisons. Evaluate arithmetic, compositional reasoning and logic as candidate precursors to harder mathematical tasks. Use verified answers and contamination controls. Fit regularized probabilistic models A (loss), B (loss + compute), C (B + prerequisite scores). Split by checkpoint chronology and hold out entire model sizes/families; fit preprocessing and dependency selection only on training data. Never use future checkpoint features. Compare log loss, Brier score and calibration, with clustered uncertainty intervals. Report negative results and missing data.

## Falsification
The hypothesis is unsupported if C fails to improve held-out predictive log loss over B with uncertainty intervals excluding zero improvement, or if gains disappear under family holdout or leakage controls. Distinguish conditional capability forecasts from calendar-time forecasts. No claim of a universal perplexity threshold or intelligence explosion is assumed.

## Status
Protocol initialized; empirical evaluation pending.
