# Baseline specificity audit: executed 2026-12-01

Protocol: 738dc7e2e9bf2bca6c7de168e158ac9a0b60fd56. Script: 3229db0b58746923e8bba52d085f300037d4af91. Two local CPU executions (NumPy 2.3.5) produced byte-identical JSON. Reproduce with `python scripts/baseline_specificity.py olmo_common_support.json ada_math_results.json baseline_specificity.json`. Inputs from previous research artifacts; SHA256 respectively 807bc12e3a5e774275bfe242751fd46da2d6c99ff7dc220fb57fef04629fb549 and aa3975ef2ada36bffbd3ef8f7401386e14bb559d3f22624c1a48dcc7b910317d. Output SHA256 dea0878fdb69d25efd85e611447801fa0667b029cb0203bfeb1286d66b7cc5be. Full JSON delivered as a research attachment; this repository note archives the key numerical results. No new data; exploratory known-outcome reanalysis, not independent validation.

## Olmo (31 train, 236 test; 36 nonoverlap)

Equal-size macro weighting pools both 32B segments, then weights 7B and 32B equally. Log loss, aggregate squared error, calibration bias (predicted minus observed probability):

| Model | Micro log loss | Macro log loss | Macro squared error | Macro bias |
|---|---:|---:|---:|---:|
| Persistence | .467424798 | .497638579 | .000101516 | -.001397653 |
| Mean increment | .467414102 | .497632723 | .000098998 | .000286287 |
| Target-only residual | .475817221 | .502614115 | .001665028 | -.033643827 |
| Target history residual | .476997243 | .503326627 | .001908376 | -.036129917 |
| Loss + compute residual | .468240673 | .498135846 | .000215917 | .009811293 |
| Loss + compute + history residual | .468247243 | .498062866 | .000211009 | -.010308346 |
| Add static precursors | .467302028 | .497556951 | .000075484 | .001192193 |
| Add velocity | .467308269 | .497562365 | .000077246 | .001261661 |
| Add curvature | .467458776 | .497648549 | .000100067 | -.003559448 |

Macro persistence minus static +.0000816283; 3-horizon conditional block range [-.0001312373,+.0002600238], nonoverlap +.0001980632. Mean increment minus static +.0000757723, range [-.0001361734,+.0002345491]. Loss+compute+history minus static +.0005059151, range [+ .0002413836,+.0007088434], but 7B segment effect negative (-.0000700562). Static beats persistence per segment but not throughout the block sensitivity analysis. Target-only residual models extrapolate poorly, likely due in part to fitting only 7B and predicting 32B. Derivatives still do not help on macro point estimates. These are block sensitivity extrema, not confidence intervals.

## Ada (previous predictions rescored; no model refit)

| Model | Primary log loss | Reduced log loss | Reduced squared error | Reduced bias |
|---|---:|---:|---:|---:|
| Persistence | .641714655 | .649280365 | .000516308 | -.001015625 |
| Step-only residual | .641736126 | .649103550 | .000433798 | -.000712457 |
| Target history level | .641574051 | .649229222 | .000494719 | .004949900 |
| Static level | .641576936 | .649100259 | .000433645 | .003046165 |
| Residual history | .641637687 | .649166392 | .000464610 | .002910691 |
| Residual static | .641627796 | .649146569 | .000455152 | .002565976 |
| Residual velocity | .641619953 | .649220634 | .000490175 | .002927422 |
| Residual curvature | .641604459 | .649342053 | .000548302 | .006306043 |

The reduced level-static model beats step-only residual by only .0000032903 macro log loss, so the improvement over persistence cannot be attributed specifically to prerequisite information. Step-only captures 98.17% of that absolute aggregate improvement. In the primary scenario target-history level wins. The primary has only one held-out run and the reduced two related runs. Conditional nonoverlap sensitivity for reduced static level versus persistence +.0001395627; step-only residual versus persistence +.0000842121. Full output includes calibration bins, per-run effects and block ranges. These are aggregate score forecasts, not individual-item calibration or independent-family generalization.

## Next milestone

Prioritize genuinely independent trajectories with fixed generated-answer evaluation and dense raw coordinate history. ZGCM-1 (https://github.com/zgcagi/ZGCM-1; https://arxiv.org/abs/2609.13356) documents a 7.39B model and pretraining checkpoint evaluation; only aggregate windows have been verified in the report so far, not machine-readable checkpoint rows. Do not digitize graphs and present them as exact data. For any newly acquired dataset, freeze a time-only residual control and family-level weighting before scores are examined. A static precursor effect must beat both target history and time-only drift as well as persistence. No paid computation was used. Independent CI reproduction of this audit is not yet established.
