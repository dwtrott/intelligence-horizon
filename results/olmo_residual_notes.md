# Residual logit forecasting: exploratory Olmo reanalysis

Executed 2026-12-01 UTC, NumPy 2.3.5. Input common-window archive SHA256 807bc12e3a5e774275bfe242751fd46da2d6c99ff7dc220fb57fef04629fb549 (reconstruct with scripts/olmo_common_support.py and original Actions artifact 15458159853; use NumPy 2.3.5 for byte reproducibility). Run `python scripts/olmo_residual.py olmo_common_support.json olmo_residual.json`. Two local executions gave byte-identical outputs. No new split, feature selection, hyperparameter tuning or external compute. 31 training and 236 test origins; three segments, two model trajectories. Train standardized ridge alpha=1 fits logit(destination score) minus logit(origin score); at prediction add predicted increment to origin logit. Zero increment is persistence. Mean increment is also a control. Existing matched-history features and fixed horizon are unchanged.

| Model | Log loss | Aggregate Brier | Bias (prediction minus observed fraction) |
|---|---:|---:|---:|
| Persistence | .467424798135 | .000119151998 | -.001789640067 |
| Target trend | .467512922283 | .000144404444 | -.000034229496 |
| Mean increment | .467414101578 | .000114921983 | -.000238897034 |
| Loss/compute/target history residual | .468247243479 | .000339250174 | -.015630146645 |
| Add static precursors | .467302028211 | .000081451613 | .001859484069 |
| Add velocity | .467308268580 | .000083344131 | .001930708657 |
| Add curvature | .467458776321 | .000122924187 | -.005168549223 |

Persistence minus static loss improvement .000122769925, conditional 95% three-horizon block bootstrap interval [.000053922610,.000193566372]; all three segment means positive [.000027687054,.000158359043,.000042744013]. On greedy nonoverlapping origins (n=36), improvement .000235813827. Static minus velocity -.000006240369, interval [-.000010335833,-.000002932118]; all three segments negative. Velocity minus curvature -.000150507741, interval [-.000236831848,-.000076601492]. The script outputs all calibration bins, individual predictions, and contrasts.

Interpretation: forecasting a local increment rather than the absolute level can avoid some extrapolation error; static prerequisites beat persistence on this reanalysis. Derivatives still do not help. Mean increment alone beats persistence slightly. This is an exploratory test on already inspected outcomes, not an independent confirmation. Only one training trajectory; overlapping forecast origins and dependent 32B segments; intervals are conditional descriptive summaries. No direct mathematical problem-solving target. Future external validation must fix the residual model before reading outcomes. No paid compute.
