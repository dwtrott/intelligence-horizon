# 2026-12-07 — Independent GLUE checkpoint panel: held-corpus and chronological transfer

Parent 813e367 (draft PR #8). Protocol bdc9ed54c13f1cccadc013d5236a1be47ba9da1e and code 75fd53ad876a9b8109fda9f404c2c0413b1b9543 committed before scoring. Companion: ../2026-12-07-noisy-generator/findings.md. No paid compute.

## Acquisition and design

Successfully retrieved the public numerical archive of Paraskeva et al., [Efficiency in Language Model Pre-training](https://ada-research.github.io/lm-efficiency-analysis/) and [source CSV](https://github.com/andreasparaskeva/lm-efficient-analysis/blob/main/results/data/glue_all_results.csv), git blob ae5e37f4cfe3e47f4dbddada49a4e7f71394b0fd (CLI verifies Git blob hash before execution). Archive has 4,900 data rows; use primary metric test scores at 12 explicit token anchors, exclude final and val. All 2,268 retained cells complete and unique: 27 pretraining configuration/seed trajectories (3 corpora x 3 nominal model sizes x 3 seeds), 7 tasks, 12 token anchors (25M–2B). Task metrics are accuracy except MRPC and QQP F1; bounded heterogeneous proxies, not interchangeable measures of intelligence. All groups share LLaMA-style models; hybrid corpus also differs in vocabulary size. GLUE evaluation may involve additional downstream training and noise; not a verified closed dynamical system. Do not use the public test labels to tune the original models. Here historical published test scores are the observations available to the forecast experiment.

For each of 3 held corpora and 7 origins (250M–1750M), fit only other corpora's transitions with destinations strictly before origin, calibrate only other corpora's transitions ending at origin, predict held corpus's next checkpoint. Require full vectors and lagged own score. Common driver includes task-specific terms, size, token exposure, known future gap and own history with quadratics; proxy adds other-task means and drifts; mixed adds task-labeled cross features and nonlinear products. Fixed train-standardized ridge 10 for all learned features, no tuning. Persistence, historical task score mean and historical task drift use the same information boundary; all models get task-specific calibration residuals with identical smoothing. Predict bounded point scores and probabilities of absolute change >=.05 (not bifurcation). 1,323 targets (441 per corpus); 45 events. Scoped mutation of all held destination labels separately within each fold leaves all 7,938 point/probability pairs exactly unchanged. This checks downstream target dependence, not upstream study leakage. No source score selection after outcomes, although dataset availability and completeness informed the protocol. No claim that seeds across corpora, repeated tasks, or repeated origins are independent.

## Results

| Model | MSE x1000 | Brier | Event log loss |
|---|---:|---:|---:|
| Persistence | .345101 | .035104 | .153153 |
| Historical score mean | 1.561793 | .115319 | .353883 |
| Historical drift | .360731 | .034664 | .151436 |
| Flexible common driver | .487541 | .042993 | .175593 |
| Aggregate proxy | .463944 | .043462 | .175891 |
| Mixed interaction | .611795 | .055523 | .208637 |

Mixed is 25.49% worse in MSE than common, 31.87% worse than proxy, 77.28% worse than persistence; historical drift wins aggregate event scoring, persistence wins aggregate MSE. Aggregate proxy improves common MSE about 4.84% but not aggregate event scores. Mixed loses to persistence, common, proxy on all three aggregate metrics in each corpus (3/3). It does outperform common and proxy on MSE at the earliest 250M origin; this origin-specific result does not establish transferable coupling. No nonlinear predictor superiority, despite many more observations than Marin. The mixed model is higher-dimensional and regularization fixed; not an exhaustive test of nonlinear model classes or proof of absence of physical coupling. Calibration is empirical residual transfer, not a correctly specified probability law; the observed event fraction is 45/1323.

| Held corpus | Persistence MSE x1000 | Common | Proxy | Mixed |
|---|---:|---:|---:|---:|
| BabyLM | .337025 | .515556 | .492751 | .631523 |
| Hybrid | .383645 | .603786 | .538363 | .624361 |
| TinyStories | .314634 | .343281 | .360720 | .579501 |

Exhaustive ordered three-corpus bootstrap (27 draws, percentile interpolation), common-minus-mixed MSE x1000 [-.210165,-.041243], persistence-minus-mixed [-.288079,-.245948], common-minus-mixed event log loss [-.055775,-.008888]. Descriptive resampling ranges over only three related corpus groups, not nominal population confidence intervals or independent seed inference. Leave-one-corpus averages have negative MSE and event advantages for mixed against persistence, common, and proxy. Strong negative result on a fresh panel rather than repeatedly optimizing Pythia or Marin. Future replication must freeze model classes and include entirely different architectures and selective controlled interventions; do not continue tuning this panel and present it as fresh evidence.

![Executed plot](summary.svg)

## Interpretation
These forecasts condition on measured exposure, size and own histories; other-state features may proxy latent common drivers, even if predictive improvement is observed. A negative transfer result is not evidence of independent latent capabilities. For matched selective perturbations at fixed driver, estimate signed cross responses and mixed factorial contrasts at multiple delays; at a verified equilibrium use a justified generator or discrete map derivative, not score-drift regression slopes. No observed bifurcation, causal coupling, or measured architecture compute advantage. See companion finite-noise generator theorem.

## Reproduction
Source file and frozen code refetched, core JS executed again, identical JSON for all three forecast partitions and summary, and identical SVG (audit.json). First attempt to run audit wrapper contained a syntax error before any execution; corrected and succeeded. Standalone Node filesystem wrapper and visual rendering not separately tested. No evaluation compute purchased or original model rerun. Reproduce with node run.cjs /path/to/glue_all_results.csv after obtaining the exact source blob.