# Joint residual capability factor: development results (2026-12-03)

Protocol: 2d51c718eaab8ea9b470c228bd25098fd9144be3. Executed script: e487935ce3b2e47534c75c1d6809e39a41342384, Git blob 364d48122aa17769dd8ebecccbe94e055fadc6e5, SHA256 08e774f7273b9c9967b451a347e7f95c993f74919fd0cef676f751588b60b4a4. Input: authenticated prior controlled run artifact 15765220501 (SHA256 21399dbeed157b16bce5f1bf28099f89361cc71f45e5b657a7f6e532b701b4af). Reproduce with OPENBLAS_NUM_THREADS=1 python scripts/datadecide_joint_residual_factor.py artifact.zip > results.json. Two local CPU executions byte-identical, output SHA256 d856d85c434f1a836fd9f649fd35ddd357422710cb520817dc096ec4ad55c573. Duplicate consistency, moment conditions, fold isolation and perturbation of destination/outcome fields passed. No original test rows used in calculations.

| Model | Cross-fitted log loss | Brier | Bias (probability) |
|---|---:|---:|---:|
| Historical mean | .458527209936 | .142143788327 | -.000930885207 |
| Persistence | .459960230464 | .142534120765 | -.000595984475 |
| Controls | .458100559180 | .142028838974 | -.001539794333 |
| Raw static | .458138953829 | .142041040452 | .001332026887 |
| Raw velocity | .458107849174 | .142032098276 | .001342690376 |
| Raw acceleration | .458120580972 | .142035273800 | .001455241630 |
| Residual factor level | .458098220772 | .142028358080 | -.000058306400 |
| Residual factor velocity | .458098041506 | .142028271255 | -.000064979487 |
| Residual factor acceleration | .458101996994 | .142029437532 | .000198710303 |

| Incremental contrast (positive favors added features) | Mean x 1e6 | Descriptive 95% run bootstrap x 1e6 | Positive runs |
|---|---:|---:|---:|
| Controls - factor level | 2.3384 | [-98.1681,94.9048] | 18/29 |
| Factor level - velocity | .1793 | [-8.1352,8.2773] | 15/29 |
| Factor velocity - acceleration | -3.9555 | [-17.0176,8.4964] | 13/29 |
| Controls - full factor | -1.4378 | [-112.0425,102.0969] | 18/29 |
| Raw static - raw velocity | 31.1047 | [-7.6866,67.4657] | 18/29 |
| Raw velocity - raw acceleration | -12.7318 | [-60.8428,36.6659] | 10/29 |

All 352 origins from 29 runs, broad-corpus holdouts C4 (24 origins/2 runs), DCLM (190/16), Dolma (138/11). Top residual PC explains 38.33%, 40.05%, 37.33% in respective fitting folds. Loadings elementary/high-school/formal logic: [-.52185,.47188,.71064], [-.64628,.39011,.65585], [.71989,.07817,-.68967]. Mixed signs; the estimated factor is a contrast, not a common positive competency axis. Raw velocity helps relative to raw static in all three development folds but does not beat controls in the pooled score. Acceleration worsens factor forecasts in all three folds. Pooled calibration bias improves for factor models but log loss gain is negligible. Related runs and overlapping histories invalidate independent-origin inference; run bootstrap is descriptive, not confirmatory. Only three broad corpus groups, same architecture, development reuse. A different factor/measurement model is not ruled out.
