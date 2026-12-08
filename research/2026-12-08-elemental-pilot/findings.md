# 2026-12-08 — First ElementalTask public-pivot held-family pilot

Frozen protocol 4d34762, source 4f935a5. PR #8. No paid compute. This is a new real-model panel relative to our prior GLUE study, not a fresh intervention.

## Provenance
The reviewed HF v0.1 trajectory ZIP (https://huggingface.co/datasets/elemental-tasks/paper-artifacts) could not be downloaded in the execution container (DNS resolution failure). Instead the original GitHub public results directories at https://github.com/KaiserWhoLearns/ElementalTask/tree/main/results were accessible through the GitHub connector. We retrieved exactly 28 original CSV pivot files for four models and seven tasks, archiving original strings, paths and blob SHA in four JSON files. This is NOT the reviewed v0.1 release; the older public pivots may differ in scoring or coverage, and the upstream provenance must be checked before publication. Original authors are credited via https://arxiv.org/abs/2604.08510. One Amber first-letter series was seen before protocol commitment; later OLMo and Pythia checkpoint labels inspected for schema, not their outcomes. Exploratory.

After excluding main aliases and sorting each series numerically (Amber checkpoint ID, OLMo token label, Pythia step), there are 70 checkpoints, 490/490 observed task scores for the selected panel: Amber 12, OLMo2 1B 22, OLMo2 7B 22, Pythia 6.9B 14. Relative progress is divided by the final non-main first-letter checkpoint identifier; this is a design-relative proxy, not equal physical compute or token exposure. OLMo stage-one only and differing training histories; no replicate seeds. Source schedule metadata available by assumption.

## Forecasting test
198 adjacent target transitions from three compositions (first_upper, lower_first, lower_reverse). Four component skills are first letter, uppercase, lowercase, token reversal. 99 origins lack >=8 chronological other-family training rows; 99 eligible forecasts scored, 15 absolute score-change events >=.05. No destination labels used for features, fit or calibration; hold out whole model family, fit per task only with other-family destination relative progress <= held origin. 495 checks mutating all held-family destination labels and refitting at fixed origin leave all predictions and probabilities unchanged. This does not rule out upstream evaluation contamination, schedule-derived metadata dependence, or feature misspecification.

Common driver ridge predicts delta using nonlinear own-state/progress/horizon features. Aggregate adds mean component score. Mixed adds relevant pair levels and product to aggregate; this cannot isolate product-only effects since the pair main effects are added simultaneously. Persistence predicts current score, historical average training destinations. Scores clipped [0,1]. Empirical train residual event probabilities not held-out calibrated; persistence forecasts no event. Family-balanced metrics:

| Method | MSE | Brier |
|---|---:|---:|
| Persistence | .001690631 | .151178 |
| Historical mean | .312425874 | .178819 |
| Common driver | .122883144 | .328075 |
| Aggregate proxy | .118100288 | .301997 |
| Mixed | .068648117 | .331697 |

Mixed has 44.1% lower MSE than flexible common-driver but 40.6x persistence MSE and worse Brier than common driver. Persistence wins on MSE in all three held families. Mixed wins over common only in OLMo; full support of the 27 three-family bootstrap resamples for common minus mixed MSE is [-.03014019,.19331254], not a population confidence interval. The OLMo and Pythia families have different schedules, corpus histories and model sizes; no causal interpretation.

![Actual held-family comparison](forecast.svg)

## Flat-task sensitivity (post hoc, no refitting)
The lower_reverse score is exactly constant across all 33 scored transitions within model: Amber and Pythia 1, both OLMo 0. This is suspicious as an empirical capability measurement (could reflect scoring semantics, task configuration or a truly flat score); we cannot verify the underlying evaluator here. It creates almost all of the mixed-over-common pooled MSE advantage. When excluding that task after scoring, family-balanced MSE is .00253595 persistence, .02256393 common, .02419379 aggregate, .03812160 mixed (69.0% worse than common). This is a descriptive sensitivity analysis, not a new independent experiment. Do not interpret this flat task as real capability transition or as an error proven in upstream code. Require provenance check of exact tasks/evaluators and reviewed release before drawing stronger conclusions.

## Scientific implication
No evidence of useful mixed-model predictive transfer beyond persistence in this panel. This adds an independent but small real-panel negative result, not a disproof of endogenous coupling. A predictive feature from another capability can proxy unobserved common drivers; a flexible latent common cause could explain any single trajectory. Stronger evidence needs independent changes in data mixture or targeted capability interventions holding known driver and other initial states fixed, a nested main-effect vs interaction-only comparison, item-level uncertainty and external replication. A benchmark score jump is not evidence of a Jacobian eigenvalue crossing. Use bounded state dynamics and identifiable intervention responses, not stability claims from fitted observational score curves.

## Reproduction and limits
Refetched source and all four committed data archives reproduced summary, individual forecasts and SVG byte-for-byte (audit.json). Standalone Node CLI and SVG rendering not checked. Post hoc decomposition archived separately. Protocol decisions (seven tasks selected by names and availability, normalization, ridge, fold restrictions, event threshold) mine; no score-dependent tuning of models. No architecture cost comparison or empirical bifurcation. Next: acquire reviewed full archive, validate lower_reverse and other task definitions, add additive pair control and lag-aware models, preserve model-family/time holdouts and item-level measurement uncertainty.