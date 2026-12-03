# CrystalCoder frozen checkpoint-order pilot — 2026-12-03

Execution: https://github.com/dwtrott/intelligence-horizon/actions/runs/47057889834 (success; job 144085751622; head 7d5f32c381ba66d3abafc713280ab633515b36f9). The rounded lattice gate passed all three metrics on 42 training and 24 held-out checkpoint rows; raw acquisition repeated and digest matched the earlier pin. The pilot ran twice and compared byte-identical results. The permanent archive at results/crystal_rounded_executed_archive.json preserves parsed runner-log raw and normalized panels, predictions, fits, intervals and independent numerical audit. Reproduce offline from that archive by extracting its panel to a JSON file and running python scripts/crystal_checkpoint_order_pilot.py fit panel.json result.json (Python 3.11, numpy 2.2.6, scipy 1.15.3). Compare parsed metrics/predictions within 1e-6; input byte hash requires canonical Python serialization with sorted keys, compact separators and trailing newline. Artifact ZIP SHA-256 is runner-reported, not independently verified.

36 fit / 23 held-out forecast origins; fixed two-observation horizon, actual irregular spacing in one-sided five-observation quadratic features, training-only feature normalization. Results are from one CrystalCoder phase, not a cross-family transfer fit.

| Model | Log loss | Brier | signed bias (percentage points) |
|---|---:|---:|---:|
| Persistence | .285594334 | .076336531 | -.5010 |
| Historical average | .285844374 | .076370415 | -1.0034 |
| Target history + step | .285620227 | .076341531 | -.8048 |
| Static precursor | .285596724 | .076337554 | -.7828 |
| Velocity | .285624999 | .076341608 | -.7932 |
| Acceleration | .285647333 | .076344773 | -.8039 |

Paired circular moving-block bootstrap (length 4, 10000 replicates): improvements (baseline minus augmented log loss, times 1e6): static over history +23.503 [3.442,44.177]; velocity over static -28.275 [-66.363,0.007]; acceleration over velocity -22.335 [-41.705,-8.383]; velocity over persistence -30.665 [-150.095,87.624]; acceleration over persistence -53.000 [-182.414,69.912]. Both derivative additions fail to improve the primary nested comparison. Persistence remains the best point estimate. All forecasts fall within the lowest 0–0.2 reliability bin, so fine calibration is unresolved. Descriptive intervals from one trajectory, overlapping horizons and nonstationary data; no population inference. Independent JS reconstruction performed 1614 checks of the count lattice, units, split, one-sided features, predictions from saved coefficients and metrics, max absolute discrepancy 2.45e-15; not a separate optimizer fit or bootstrap replication.

## Availability gate
Although the runner finds zero timestamp inversions, all 66 evaluation log timestamps span just 0.072072 seconds. This is strong evidence of bulk logging rather than evidence of contemporaneous measurement availability. The result is a retrospective checkpoint-order-only pilot, not a validated prospective forecast. No actual validation loss or physical compute control; step is a proxy. ARC-Easy and HellaSwag are candidate correlates, not established mathematical prerequisites; GSM8K is not advanced mathematics. No causal, emergence or independent-family generalization claim. Do not tune on this now-inspected split.

## Next data acquisition leads (score-blind)
- Amber: source authors explicitly identify equally spaced training-step/token checkpoint indices and checkpoint-to-score correspondence (https://huggingface.co/IFM/Amber/discussions/3). Audit independent math perplexity and downstream checkpoint identities/availability before numeric acquisition. Do not assume perplexity is held-out or comparable without corpus and units.
- Liu et al., arXiv:2604.01025v2 (2026-11-06), https://arxiv.org/abs/2604.01025, investigates in-training probes with OLMo3 and Apertus. Repository https://github.com/CLCS-SUSTech/Probe-Prediction inspected at tree b3fd4347982579cf75294e41a8302178ac1a976a: no GitHub releases; only JSON configuration files, no CSV/JSONL/Parquet/numerical checkpoint panel among checked tree extensions. This is a lead for original scored checkpoint trajectories, not acquired data. Probe estimates must not substitute for observed capability outcomes. Request/check upstream data release before any inference compute.

No paid compute requested. No changes to the original frozen model or split. Full controlled milestone in issue #1 remains open.
