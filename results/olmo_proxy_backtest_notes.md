# Olmo stage-1 proxy forecasting: verified result (2026-12-01 UTC)

Frozen manifest: results/olmo_proxy_split_manifest.json (commit 628ce93262f7bce605c6354a4ad4f74c509d26b6).
Executed code/workflow: 32d4decf170fb2ee57ca36805d4a2adaf2e6afcb.
[Successful CPU run](https://github.com/dwtrott/intelligence-horizon/actions/runs/46590039091), job 142445349322.
[Full artifact](https://github.com/dwtrott/intelligence-horizon/actions/runs/46590039091/artifacts/15458159853) contains the aligned observed scores, feature histories, fitted coefficients, predictions and manifest/coverage checksums. Log-derived aggregate results are committed permanently in ci_olmo_proxy_backtest.json. The artifact is subject to GitHub retention.

All 336 evaluation coordinates matched the independently logged exact token counter, with zero missing/mismatching anchors. Frozen coverage hashes matched. Irregular-spacing, exact horizon and future-value perturbation self-tests passed. The fixed 83,886,080,000-token forecast horizon is 20,000 steps at 7B and 10,000 at 32B. Train on early 7B only; test 28 later 7B, 183 middle 32B and 57 late 32B origins, 268 total. The two 32B segments belong to one trajectory.

| Model | Log loss | Aggregate Brier | Mean calibration bias (prediction minus outcome) |
|---|---:|---:|---:|
| A loss | .466368057 | .000576549 | -.019344 |
| B loss + compute | .466748948 | .000681152 | -.021290 |
| C B + static precursors (supplementary original contrast) | .465128707 | .000234792 | -.007061 |
| D B + target history | .468525496 | .001240959 | -.027046 |
| E D + static precursors | .465470701 | .000335302 | -.007718 |
| F E + precursor velocity | .465493908 | .000343360 | -.007509 |
| G F + precursor curvature | .471067021 | .002257081 | -.018286 |
| Persistence | .464620702 | .000114930 | -.001681 |
| Target trend | .467094908 | .000811620 | -.000252 |

Paired descriptive bootstrap, positive is improvement:
- B minus C: .00162024 [ .00148868, .00175739 ].
- D minus E: .00305480 [ .00273992, .00333835 ].
- E minus F: -.00002321 [ -.00006069, .00001370 ].
- F minus G: -.00557311 [ -.00733312, -.00422173 ].
- Persistence minus F: -.00087321 [ -.00104746, -.00072657 ].

Velocity contributions (E minus F) by segment: later 7B -0.00000369; middle 32B -0.00005012; late 32B +0.00005360. Curvature worsens all three. No monotonic scale conclusion. Static precursors improved fitted baselines, but no augmented model beat persistence overall. Brier is squared error of aggregate benchmark fractions, not individual-question Brier. Calibration bin counts and means in JSON.

## Limitations and next falsification check

This is cross-size transfer within Olmo, independent of the earlier Pythia/DataDecide dataset work, not a universal cross-family coefficient transfer. Only one training size: compute coefficient cannot identify independent size effects. ARC-Challenge logged accuracy is a proxy, and the gold math BPB precursor is teacher-forced, not free-response mathematics. No novel capability event is established. The 5-origin moving block is shorter than the overlapping 10-origin horizons in 32B. Its intervals must not be treated as population confidence intervals. Unequal cadence makes the fixed five-observation derivative window span about 167.8B tokens in 7B versus 33.6B tokens in 32B, a confound in scale comparison. Sampled histories passed frozen step hashes but are not guaranteed exhaustive; exact token match does not independently verify evaluator protocol or item-level denominator.

Next robustness check (exploratory because these outcomes are now known): retain all frozen splits/horizon, require full common historical support, compare causal 167.77B-token windows with at least 5 points, use longer temporal blocks spanning at least the forecast horizon, and report equal-segment as well as forecast-weighted summaries. Keep original result immutable. Test genuine emergence separately using free-response solve-rate checkpoints and prespecified event thresholds; do not tune thresholds on these outcomes. No GPU or paid compute used.
