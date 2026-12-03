# OLMo2 13B MATH-500 forecast: verified negative derivative result

Frozen implementation: 7e3b25897683e3e702e12f41a7e89deec5449a4a. [Successful CPU execution](https://github.com/dwtrott/intelligence-horizon/actions/runs/47208958598); [artifact](https://github.com/dwtrott/intelligence-horizon/actions/runs/47208958598/artifacts/15776037698). ZIP SHA-256 independently verified: 1313ddb31870c0621917bbc298c83bc511b04a0db9564ccb43f1047feda2e1f0. Internal results.json SHA-256: 83f472c5d5b2522ba4eb418854180f7d02714bcb97b246a00609f160755fbadd. Upstream parquet SHA-256: 546f4086b360c99dd839e0aa9ad22ccac871f9a6dc5581a372d06d72a126550b.

63 fitting and 28 testing origins, 117 distinct checkpoint rows; disjoint checkpoint sets, five historical observations, 16,000-step horizon. One training trajectory. All values below are per forecast origin, equal weight. Calibration bias is predicted minus observed.

| Model | log loss | Brier | bias (percentage points) |
|---|---:|---:|---:|
| historical mean | .223817979173 | .055352542857 | -.028571 |
| persistence | .224490875511 | .055425428571 | +.078571 |
| trend | .227402376816 | .055754480000 | +.298571 |
| controls | .224050564246 | .055374159681 | -.544338 |
| static | .223984650089 | .055368040040 | -.420255 |
| velocity | .223974180956 | .055365193482 | -.450589 |
| acceleration | .224009134604 | .055368634489 | -.439872 |
| smooth level | .223978047586 | .055367530546 | -.423581 |
| smooth velocity | .223981810976 | .055367518026 | -.381114 |
| smooth acceleration | .223979469443 | .055367196439 | -.396270 |

Paired log loss improvements (positive favors adding feature), multiplied by 1e6. Frozen moving-block 95% descriptive intervals; secondary sensitivity uses gap-preserving stratified circular blocks, lengths 4 and 8, 20,000 resamples each, fixed segment weights (11,3,14 origins).

| Contrast | mean | frozen | gap L4 | gap L8 |
|---|---:|---|---|---|
| controls - static | 65.914 | [-38.764,128.375] | [-25.290,157.114] | [-16.890,149.068] |
| static - velocity | 10.469 | [-243.568,230.516] | [-185.249,189.485] | [-143.565,164.953] |
| velocity - acceleration | -34.954 | [-85.179,46.202] | [-109.231,38.521] | [-87.821,18.795] |
| controls - acceleration | 41.430 | [-212.559,333.030] | [-135.713,225.072] | [-116.366,200.762] |
| controls - smooth level | 72.517 | [-37.285,138.018] | [-18.825,164.390] | [-7.436,152.368] |
| smooth level - smooth velocity | -3.763 | [-78.996,109.957] | [-102.482,83.151] | [-77.207,68.137] |
| smooth velocity - smooth acceleration | 2.342 | [-54.154,42.028] | [-28.308,37.328] | [-24.704,29.220] |
| controls - smooth acceleration | 71.095 | [-29.352,212.829] | [-56.017,198.749] | [-42.737,184.643] |

Independent local reconstruction from downloaded JSON used closed-form derivative weights, augmented least squares, and scipy.optimize.root on penalized objective gradients. Two executions byte-identical. Maximum discrepancies: features 7.1054e-15; predictions 3.6314e-13; metric 9.5886e-14; bootstrap 3.5537e-14. Max independent gradient norm 1.0538e-13. This validates numerical execution, not upstream raw acquisition.

## Interpretation and next gate
Historical averaging wins all fitted models in log loss and Brier. Raw velocity gives a tiny positive incremental difference but every uncertainty interval includes zero; acceleration worsens the raw model. Regularized velocity worsens the smoothed level model. The gap-preserving bootstrap is a retrospective sensitivity, not a newly frozen experiment; neither bootstrap establishes population inference from one run. Raw slope is the window-average linear slope, not a quadratic endpoint slope. Smoothed slope estimates an endpoint and has a larger L1 noise gain (1.6178 vs 0.6); acceleration gain is smaller (0.8170 vs 1.1429). Do not treat them as identical estimands. Paloma column is source-labeled logits_per_byte_corr, numerical equality checked against primary_score; exact unit/aggregation semantics still require upstream code verification. Compute is proxy, not physical measured FLOPs.

MATH-500 destination accuracy spans 1.4–5.4% fitting and 4.2–7.4% testing, with maximum 7.6% anywhere in selected panel; held-out mean 5.8786%. Consequently, even an illustrative 10% proficiency threshold has no positive events in this panel. This retrospective support check is not a forecast or an emergence test. Need independent runs and higher proficiency regimes with synchronized loss and item-level evaluation provenance. The 7B data lack matched loss, so scale-transfer is not established. Do not reuse this inspected holdout for confirmatory model selection.
