# Frozen raw-score held-out results (2026-12-01 ET)

Both jobs in [run 46790043751](https://github.com/dwtrott/intelligence-horizon/actions/runs/46790043751) completed successfully at head 0f1f94d865f6dd62d4ae5b6126c601b885daa488. The frozen fit blob is c43460c85c12fc7e02ee1a435135670d8d3ba311. Full local training result SHA256 37ce658711e21f32a10d426af06c521ac75fc79a168d9e9e29cec34a7dd5e288 agrees with the committed compact fit. Coverage SHA256 f630495c07deeb22c69093250861bb9692514901103aa7450fbb20a66c21d2f3.

Verified downloaded ZIP SHA256:
- [GRPO n32](https://github.com/dwtrott/intelligence-horizon/actions/runs/46790043751/artifacts/15562140459): 120629ba4a422d5c5d1dbf12474169aa8a2622d0498d67a53af8f34616f0dca0
- [Reinforce-Ada n8 normstdtrue](https://github.com/dwtrott/intelligence-horizon/actions/runs/46790043751/artifacts/15561622115): c4a47071ebb3e96f27eef13f6c91fab2364747fb7ed296761d79c0931101cf2a

Independent local replay checked every file's metadata, aligned item counts across both held-out runs, exact origin windows, all 160 aggregate and item forecasts, metrics and calibration-bin sums within absolute 2e-12. Normal-equation weights were used instead of pseudoinverse. Two runs produced byte-identical full JSON (SHA256 5d488561c5788d226aad0f8148ad395853f1228391e5e429a384b47dc837327e). 52 files, 1,627,392 binary scores summarized in authenticated archives, 16 origins, 675 target items per origin, 272 precursor items. No refitting. The initial replay had an incorrect expected total-count literal; corrected to 2*64*(12*272+14*675), with no change to forecasts. Eleven models including persistence (ten fitted models).

| model | aggregate log loss | aggregate MSE | bias (fraction) | item log loss | item ECE |
|---|---:|---:|---:|---:|---:|
| energy_acceleration | .649960587 | .000426479 | .002142550 | .273893955 | .004540805 |
| uncorrected_acceleration | .649965411 | .000428760 | .002166477 | .273899500 | .004605957 |
| velocity | .649971252 | .000431441 | .002904133 | .273897827 | .004663242 |
| energy_velocity | .649974927 | .000433284 | .002253730 | .273910788 | .004612795 |
| uncorrected_velocity | .649978459 | .000434953 | .002269445 | .273914777 | .004614287 |
| acceleration | .649989193 | .000440028 | .002295188 | .273926918 | .004617134 |
| static | .649989546 | .000440205 | .003156828 | .273921161 | .004682573 |
| step | .649998182 | .000443343 | -.000645851 | .273920504 | .004335172 |
| history | .650062193 | .000474767 | .003030708 | .274010667 | .004712467 |
| target | .650138198 | .000511054 | .006421071 | .274071051 | .005579816 |
| persistence | .650176675 | .000526777 | -.000962095 | .274117276 | .004942041 |

Item forecasts are smoothed origin item probabilities with the same fitted aggregate logit increment; they are not separately fitted item models. Item ECE pools fixed ten equal-width bins. Aggregate MSE is error against observed pass fraction, not binary-response Brier score.

Paired aggregate log-loss reductions (positive favors added feature), units 1e-6:
| comparison | all | GRPO n32 | Ada normstdtrue | horizons nonoverlap | strict disjoint |
|---|---:|---:|---:|---:|---:|
| static - velocity | 18.2944 | 49.6238 | -13.0350 | -1.2000 | 80.0816 |
| velocity - acceleration | -17.9417 | -49.5460 | 13.6626 | 1.5106 | -63.2047 |
| acceleration - energy_velocity | 14.2664 | 30.6925 | -2.1597 | .4909 | 57.2471 |
| energy_velocity - energy_acceleration | 14.3397 | 33.6377 | -4.9584 | .0478 | 57.8666 |
| step - energy_acceleration | 37.5943 | 9.5873 | 65.6014 | 42.9292 | -15.7499 |
| persistence - energy_acceleration | 216.0874 | 355.8277 | 76.3470 | 127.4321 | 602.9640 |
| uncorrected_acceleration - energy_acceleration | 4.8238 | 10.6456 | -.9980 | .1176 | 19.4473 |

Nonoverlap origins 550,650,750,850 (horizons touch; histories overlap). Strict disjoint origins 550,900 per run (history and outcome windows disjoint). These are descriptive sensitivities, not population confidence intervals: only two related configurations, shared benchmark items, overlapping temporal windows, and one family. The final GRPO n32 target drops from 38.4954% at step 900 to 29.9028% at step 1000; all frozen models miss this decline. Retained unchanged. No general corpus loss or physical compute. The step model is a fitted increment using step and origin target; it is not an independent compute measurement.

Conclusion: corrected full derivative-energy model is best on pooled aggregate and item log loss, but its improvement over step is only .0000375943, strict disjoint windows reverse that comparison, and the target-only increment wins on the Ada configuration. Both energy increments reverse sign on Ada. Step also has better pooled item ECE and absolute aggregate calibration bias. No robust universal derivative advantage, no independent-family validation, no evidence of novel capability emergence. Raw grading discrepancy and sampling dependence unresolved. Do not tune using these outcomes. Next independent-family acquisition should use an outcome-blind metadata inventory and frozen splits; distinguish parameter scale from rollout count. No paid compute requested.
