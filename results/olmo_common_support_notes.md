# Olmo common temporal support: executed exploratory sensitivity analysis (2026-12-01 UTC)

Source: [verified Actions artifact 15458159853](https://github.com/dwtrott/intelligence-horizon/actions/runs/46590039091/artifacts/15458159853), extracted olmo_proxy_backtest.json SHA-256 f3ee54ffec2660cb7a3ed5ffb415d723bdbcb455e8bc807aa63761aa51f95cf7. Original frozen outcome splits are unchanged; this analysis was designed after seeing the original outcomes, so is not confirmatory.

Reproduce: extract the artifact, install NumPy 2.3.5, then run `OPENBLAS_NUM_THREADS=1 python scripts/olmo_common_support.py olmo_proxy_backtest.json olmo_common_support.json`. Executed twice on local CPU; outputs byte-identical, output SHA-256 807bc12e3a5e774275bfe242751fd46da2d6c99ff7dc220fb57fef04629fb549. Script SHA-256 b087a3cd67f4326c61eaafe4f13e8d11db32ba994b8ff66eedd7ec66ba910f8f. No paid compute. New script not yet independently CI-executed. The original artifact and frozen manifest supply all observed rows; no fabricated observations. Source artifact is subject to retention.

Common support: require exact lower endpoint 167,772,160,000 training tokens before origin (2 forecast horizons), at least five measurements, use all observed points through origin only. Both variants use identical eligible train/test rows, unchanged ridge and target, original five-point vs common-duration target/precursor derivatives. Original feature recomputation passed on every row; truncation-invariance checked on every eligible row. 31 train, 236 test (28 later 7B, 167 middle 32B, 41 late 32B), excluding 32 test origins without full history. Five vs 21 points per window at 7B vs 32B.

| Model | Matched five-point log loss | Common-duration log loss | Common Brier (aggregate fractions) | Common bias |
|---|---:|---:|---:|---:|
| A loss | .469022881 | .469022881 | .000548218 | -.019291 |
| B compute | .469335604 | .469335604 | .000633960 | -.020727 |
| D target history | .470891200 | .470384580 | .000943504 | -.025502 |
| E static | .468153520 | .467844987 | .000211515 | -.007440 |
| F velocity | .468177687 | .467841309 | .000210953 | -.007264 |
| G curvature | .474001220 | .468773614 | .000469697 | -.015471 |
| Persistence | .467424798 | .467424798 | .000119152 | -.001790 |
| Target trend | .469879623 | .467512922 | .000144404 | -.000034 |

Positive paired log loss contrast means improvement. Common-support results:
| Contrast | Forecast weighted | Equal segment | Equal trajectory (32B segments pooled) | Descriptive 95% 3-horizon block interval | Nonoverlapping 36 origins |
|---|---:|---:|---:|---:|---:|
| D-E | .002539593 | .003488586 | .001421083 | [.002347327,.002740200] | .001755522 |
| E-F | .000003678 | .000012625 | .000000491 | [-.000000008,.000010608] | -.000000008 |
| F-G | -.000932306 | -.001295324 | -.000535423 | [-.001093284,-.000768038] | -.000680315 |
| persistence-F | -.000416511 | -.000902770 | -.000223826 | [-.000472575,-.000307318] | -.000167309 |
| trend-F | -.000328387 | -.000808002 | -.000117784 | [-.000412681,-.000194761] | -.000113236 |

For E-F the one-horizon block interval is [-.000005766,.000011016]; five-point matched E-F is -.000024167, F-G -.005823533. The matched common window reduces curvature penalty by approximately 84%, but curvature still hurts every segment and no model beats persistence overall. Common E-F segment effects (7B, middle 32B, late 32B): -.000003688, -.000005817, +.000047381. Same-size segments disagree. Target trend becomes nearly as strong as persistence and beats F.

Calibration: common F fixed probability bins [0.7,0.8): n=52, mean prediction .782908, observation .784474; [0.8,0.9): n=184, prediction .821487, observation .830362. Persistence: n=69, .782807/.788161; n=167, .833194/.833510. Script generates complete calibration, prediction rows, contrasts and both sets of block intervals.

Limitations: only one fitting size and two dependent 32B segments. Equal trajectory weights do not create independent families. Blocks span one or three forecast horizons within segments (three-horizon candidate counts 22/137/11); overlapping blocks, endpoint selection and truncation of resampled blocks mean intervals are descriptive, not population confidence bounds. Nonoverlapping forecast intervals still share feature history. Equal duration does not equalize observation density, curriculum or measurement noise; not a causal attribution. No genuinely emerging or free-response mathematical capability has been assessed by this reanalysis.

Next falsification: causal persistence-anchored increment models with frozen hyperparameters on genuinely unseen trajectories; seek free-response math solve-rate histories with multiple independent runs, rather than reuse these known outcomes as confirmation.
