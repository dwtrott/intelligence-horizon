# ZGCM independent-family replication: verified 2026-12-01

Frozen manifest 18446e97a0985345c96f8516d87abd57acfcd4db; executed implementation 3137d0f8264136471253f40d31b69c2d3ba4c6f0. CI job succeeded including source acquisition, two-budget equality checks, temporal truncation invariance, ridge fits and artifact upload: https://github.com/dwtrott/intelligence-horizon/actions/runs/46636082969 . Downloaded artifact https://github.com/dwtrott/intelligence-horizon/actions/runs/46636082969/artifacts/15480844267 SHA256 627e0b8f7a5f20188063b25ef5f17dfe2c9589738998d2bd52455a9944532c33 independently verified locally. JSON manifest hash 0586c6aed487199f354776bc2771bc9b6a5957b24ea4adefa5d842bcdca9b424. 33 training and 30 holdout origins, 15 nonoverlapping. One 7.39B trajectory, ARC-Challenge 5-shot target, not free-response math. Log loss is aggregate fractional Bernoulli cross entropy; squared error is at checkpoint-level, not individual-item Brier. Bias = prediction minus observed.

| Model | log loss | squared error | bias |
|---|---:|---:|---:|
| persistence | .543081658 | .002107747 | .003645833 |
| level loss | .547990093 | .004218062 | -.055036091 |
| level compute | .539762099 | .001009641 | -.004438867 |
| level history | .539661066 | .000975632 | .001894805 |
| level static | .539832955 | .001033959 | -.004243989 |
| level velocity | .539454616 | .000903484 | .006442800 |
| level curvature | .543839777 | .002302929 | .032138188 |
| residual history | .539818860 | .001029907 | .001575536 |
| residual static | .539938191 | .001071508 | -.003983330 |
| residual velocity | .539565513 | .000939112 | .006388300 |
| residual curvature | .544816888 | .002593176 | .034579294 |

Direct paired contrasts recomputed locally from archived predictions using baseline_specificity.audit. Positive improvement favors added predictors. Block ranges are extrema of complete three-horizon blocks, not confidence intervals.

| Contrast | mean improvement | nonoverlap | block range |
|---|---:|---:|---|
| level history -> static | -.000171890 | -.000588681 | [-.001215010,.000729573] |
| level static -> velocity | .000378339 | .000951755 | [-.001624823,.002382635] |
| level history -> velocity | .000206450 | .000363074 | [-.001208959,.001457480] |
| level velocity -> curvature | -.004385161 | -.003502009 | [-.009593993,.000694229] |
| residual history -> static | -.000119331 | -.000539771 | [-.001073580,.000498422] |
| residual static -> velocity | .000372678 | .000834767 | [-.001371065,.002306090] |
| residual history -> velocity | .000253347 | .000294996 | [-.001082571,.001399166] |
| residual velocity -> curvature | -.005251375 | -.004604544 | [-.010700822,.000375014] |

History alone beats persistence (.003420592 level improvement, block range [.000766838,.007292717]). Velocity has small positive incremental effects unlike Olmo, but all direct velocity ranges cross zero. Static prerequisites fail to improve history alone. Acceleration hurts. This is independent-family replication of procedure, not transfer of coefficients; different horizon and metrics, one trajectory, no population confidence interval. No claim of mechanism or genuine emergence.

## Next exploratory audit (frozen before executing)
Use only the 33 training origins for rolling-origin model selection. For each training origin, fit on prior rows whose destination strictly precedes earliest validation history; require at least 12 such rows. No hyperparameter tuning. Candidates are the already defined fixed unit-ridge level/residual models (loss, compute, history, static, velocity, curvature), persistence, mean increment and target trend. Three nested candidate sets: baseline (through history), baseline+static, baseline+static+velocity, and full (including curvature). Choose minimum inner mean fractional log loss, ties lexicographically; refit winner on all 33 training rows and score original 30 heldout origins; report choices, inner sample size, calibration, block and nonoverlap contrasts. Known-outcome exploratory analysis, not independent confirmation. Do not use test scores for selection. No paid compute.
