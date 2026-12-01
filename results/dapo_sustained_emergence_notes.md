# Executed sustained-transition audit (2026-12-01)

Protocol c48b16dd8027ce6c0b4d6d26f92d0c6977073997; implementation f5f8fc4349dbd45a1a2d36f7b8a86ab203f42f57 (Git blob c4b72649e936281df018d490e3f3e37dd9936727 matches the locally executed Python file exactly). Two local CPU executions produced byte-identical output. No new GPU or paid compute; no new independent CI execution in this cycle.

Reproduce with Python standard library:
```sh
# Extract dapo_raw.json and dapo_results.json from prior verified Actions artifact 15512080519 (run 46690967638).
python scripts/dapo_sustained_emergence.py dapo_raw.json dapo_results.json dapo_sustained_emergence.json
sha256sum dapo_sustained_emergence.json
```
Output SHA256 9e1777f53481fa098d0abd8bd93d5d0beccbe5063d068a878d43ac08c5ba9a7b.
Input checksums are enforced by the script. The full result includes all above-threshold episodes, original confirmed crossings, per-origin event labels, exclusion accounting and gate results.

All seven original confirmed crossings reproduced exactly:

| Run | Threshold | Onset | Dwell h | Dwell 2h | +/-2pp hysteresis |
|---|---|---:|---|---|---|
| legacy vai3lh0e | .4 | 250 | pass | pass | fail |
| legacy vai3lh0e | .4 | 310 | pass | fail | fail |
| 32B 0qjd0wap | .4 | 255 | fail | fail | fail |
| 32B 0qjd0wap | .4 | 290 | pass | pass | fail |
| 32B 0qjd0wap | .5 | 410 | fail | fail | fail |
| 32B 0qjd0wap | .5 | 430 | fail | fail | fail |
| 32B 0qjd0wap | .5 | 470 | censored | censored | fail |

Only three survive h of observed persistence; two survive 2h; none meet hysteresis. One 50% crossing is right-censored rather than disproven by duration. These are sensitivity conditions on observed benchmark scores, not significance tests. An interval between logged checkpoints is not observed continuously.

Original forecast splits retained, requiring all preceding h observations below threshold and complete follow-up through t+2h. Train rows purged where extended labels overlap held-out feature history. Eligible/positive origins by run (positives in parentheses):

| Run | .4 train | .4 test | .5 train | .5 test |
|---|---:|---:|---:|---:|
| legacy | 10 (1) | 0 | 10 (0) | 11 (0) |
| 32B | 25 (0) | 0 | 25 (0) | 23 (0) |
| 7B | 0 | 9 (0) | 0 | 9 (0) |
| MoE | 0 | 14 (0) | 0 | 19 (0) |
| total | 35 (1) | 23 (0) | 35 (0) | 62 (0) |

The sole eligible positive training onset is legacy step 250. Strictly disjoint feature/label support windows: .4 train 2, test 3; .5 train 2, test 5. None of the greedily selected disjoint windows are positive. No held-out positive event lineage at either threshold, so the frozen event fit gate fails. No event model fit; no new forecast log loss, calibration or uncertainty claimed.

Scientific implications: Repeated crossing plus one-point confirmation can substantially overstate evidence of a sustained transition. Neither persistence above a threshold nor hysteresis establishes novelty or statistical significance. Aggregate scores cannot identify shared problem effects, repeated-response dependence, benchmark contamination or paired change uncertainty. This is retrospective exploration, not a new independent holdout.

Data acquisition follow-up: inspected https://huggingface.co/datasets/hendrydong/reinforce-ada-eval-public/tree/main ; published files are aggregate pass@k and monitoring tables/plots, not verified matched item-level responses. Under independent draws, population pass@2 = 2 E[p] - E[p^2], so pass@1/pass@2 may help characterize item heterogeneity if estimator provenance is verified, but cannot identify cross-checkpoint covariance. Candidate new reasoning domain: Dionisopoulos et al., ICML 2026, https://proceedings.mlr.press/v306/dionisopoulos26a.html , reports checkpoint evaluations and SFT-to-RL predictors in chess; no item-level artifact or compatible frozen split verified yet, and not mathematics. Priority: acquire new checkpoint trajectories with item IDs, evaluation draws and verified held-out novelty, or verify existing pass@k estimator and coverage before a bounded noise sensitivity study. Do not lower thresholds or fit event classifiers merely to obtain a positive result.
