# Averaged-history residual forecasting: executed 2026-12-02

Protocol b211da6e5efb9bd91de4796933702d1edb0f09f5; implementation 29691724ffab26b1a4040ff333a69a97aeb7fbe8. This is exploratory reuse of previously inspected Open-sci-ref v0.02 college mathematics outcomes. No claims of fresh holdout. The original fold membership, horizon, origin-only quadratic derivative features, ridge penalty and temporal purge are unchanged; the historical five-score mean is both an offset and a fitted feature. No hyperparameter search. Training and test rows 227/255, 24 folds, 120 nested fits. BFGS and trust-exact independently optimized the same objective; maximum BFGS gradient 4.976837564771297e-7, maximum prediction difference 2.5605880499268707e-8. Two local runs were byte identical. Git blob 2b07238d5c16180bd5466cb327b006b5677b633b matches the executed file. Full JSON SHA256 8ab7ed320f4b4eac08f6c2008b01038c6f98221d49590a58b5f55d3bd5db7dfa. Reproduce from original [artifact](https://github.com/dwtrott/intelligence-horizon/actions/runs/46859199088/artifacts/15592947595), extract open_sci_v02_math_forecast.json and run OPENBLAS_NUM_THREADS=1 python scripts/averaged_history_math.py INPUT OUTPUT. Output contains all individual forecasts, coefficients, training scaling, cluster intervals and calibration. No CI execution of the new analysis claimed.

| Model | All LL | Constant LR LL | Cooldown LL | All squared error | All ECE |
|---|---:|---:|---:|---:|---:|
| mean5 | .582507386 | .584374470 | .581054834 | .001341940 | .005841162 |
| persistence | .584944566 | .586844967 | .583533611 | .002293927 | .021565236 |
| offset loss+compute | .583523470 | .585178471 | .582137091 | .001722312 | .018923179 |
| offset history | .583993857 | .585446229 | .582718655 | .001897446 | .024149246 |
| offset static | .583914045 | .585370898 | .582639977 | .001867629 | .023438879 |
| offset velocity | .584329853 | .585592633 | .583149609 | .002018331 | .025690353 |
| offset acceleration | .584293274 | .585545955 | .583118377 | .002005902 | .025788552 |

Paired improvement (positive favors additional features), pooled, descriptive 95% equal-cluster bootstrap:
- static minus velocity: -.000415809; size [-.000737884,-.000194790], corpus [-.000731522,-.000174482].
- velocity minus acceleration: +.000036580; size [-.000103654,.000225368], corpus [-.000126307,.000204592].
- mean5 minus acceleration: -.001785887; size [-.002179457,-.001392318], corpus [-.002914235,-.000598061].
- history minus static: +.000079813; size [-.000023584,.000183209], corpus [.000036989,.000125457].

Mean5 wins in every size and both phases. Full offset acceleration worsens mean5 by .001546252 (130M), .002057702 (400M), .001238384 (1.3B), .002301212 (1.7B); no monotone relationship. Full model underpredicts by 2.4997 pp vs mean5 underprediction .2094 pp. Acceleration provides no robust incremental benefit. Static beats velocity at each size. Mean5's squared error is 33.1% less than acceleration. Equal-run fractional score error is not per-item Brier; no raw regrading. Reuse of inspected outcomes makes results exploratory; cluster ranges descriptive and overlapping folds/trajectories not independent. Time and loss remain token exposure and task-specific LAMBADA loss proxies.

## Acquisition correction and candidate audit
The DataDecide section of the protocol was drafted before inspecting the complete PR file list. Repository already includes pinned DataDecide inventory, external backtest and threshold feasibility (results/datadecide_inventory_verified.md, results/ci_datadecide_external.json, results/ci_datadecide_emergence.json). Do not redo the same backtest or call DataDecide a new cohort. Earlier verified 1,410,750 rows, 1,050 groups, 147 held-out forecasts and no general corpus loss. All-model LL .519628286 vs persistence .519281809; zero positive confirmed events at 40% and 50% thresholds. Local DNS failure does not invalidate prior CI. Next DataDecide-specific work, if warranted, should focus on matched-item measurement covariance with the separate instance-level release, not retuning.

Additional candidate SimpleRL-Zoo (https://github.com/hkust-nlp/simpleRL-reason, https://arxiv.org/abs/2503.18892) spans 10 base models across Qwen, Llama, Mistral, DeepSeek and six mathematical benchmarks. Its evaluation script can export longitudinal CSVs but inspected repository README exposes endpoint tables, figures and model links rather than a downloadable scored longitudinal panel. No numerical histories acquired or inferred from plots. AIME avg@32 and pass@1 must remain distinct. Another candidate MC-Math-Rollouts (https://huggingface.co/datasets/kducohere/MC-Math-Rollouts) offers per-reasoning-prefix Monte Carlo samples, not training checkpoints; cannot use inference-time token position as training-time exposure. No paid compute, no fresh emergence forecast.

Next priority: find actual raw scored multiple-benchmark trajectories in capable independent families. Do not run more Open-Sci math model variants merely to optimize this already inspected panel. Freeze historical averages as mandatory baselines in new protocols.
