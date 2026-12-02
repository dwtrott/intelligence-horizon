# Geometry-aware cross-domain results (2026-12-02)

Protocol: cross_domain_noise_protocol.md. Run from the archived, hash-pinned inputs:
`OPENBLAS_NUM_THREADS=1 python scripts/cross_domain_noise.py open_sci_v02_forecast.json open_sci_v02_math_forecast.json cross_domain_noise.json`.

Actual local execution: Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0. Two runs gave byte-identical JSON SHA256 3c23c2dbe484407081a9ee4cdfd08ebdbdda889c076ab63d6d84ebc6ca549652 (433627 bytes); script SHA256 8dc35d4b5b3a042d4a67af912949d31432d770c342a1f75a807ae15388a3b535, Git blob 28265bd54135803dc8d7eb62ef4bdc3df33045c3. 168 fits checked with BFGS and trust-exact, max prediction discrepancy 4.144300844166615e-08, max gradient 4.976837564771297e-07. Full individual predictions and fits in generated JSON, attached to research report; this commit archives summary and reproduction hashes, not the full JSON. No CI run claimed.

255 held-out forecasts, 24 size/corpus folds; 227 possible early training origins. Fixed 24B token horizon and archived strict temporal split. Scores are run-balanced.

| Model | Pooled log loss | ECE10 (fraction) | Bernoulli Brier | Squared fractional error |
|---|---:|---:|---:|---:|
| Mean5 | .582507386 | .005841162 | .196782348 | .001341940 |
| Persistence | .584944566 | .021565236 | .197734335 | .002293927 |
| Offset loss + compute | .583523470 | .018923179 | .197162721 | .001722312 |
| Offset history | .583993857 | .024149246 | .197337854 | .001897446 |
| Static ARC precursor | .583803964 | .022288276 | .197274792 | .001834384 |
| Raw velocity | .583585382 | .020343708 | .197192890 | .001752482 |
| Raw acceleration | .583148044 | .016553979 | .197029337 | .001588929 |
| Geometry-adjusted velocity | .583586498 | .020426880 | .197193279 | .001752870 |
| Geometry-adjusted acceleration | .583379990 | .019008956 | .197115433 | .001675024 |

Raw velocity contributes +.000218582, size descriptive 95% [.000039638,.000360143]; raw acceleration contributes +.000437338 [.000293754,.000649927]. Adjusted velocity +.000217467 [.000039106,.000347460]; adjusted acceleration +.000206508 [.000003117,.000409899]. Mean5 minus raw acceleration -.000640658 [-.001351465,-.000132455]; mean5 minus adjusted acceleration -.000872604 [-.001574783,-.000233515]. Raw minus adjusted acceleration -.000231945, size range [-.000421764,.000010578], corpus range [-.000341430,-.000118111]. Positive improvement favors the second model; intervals are descriptive with very few clusters, not population confidence intervals. ECE is weighted 10 equal-width bins. Brier is expected per-question binary Brier given fractional outcomes, distinct from squared fractional score error.

| Group | Mean5 | Raw acceleration | Adjusted acceleration |
|---|---:|---:|---:|
| 130M | .563866137 | .563870781 | .564100307 |
| 400M | .579063053 | .579578941 | .580064784 |
| 1.3B | .589269728 | .589629949 | .589502587 |
| 1.7B | .597830627 | .599512507 | .599852280 |
| Constant LR | .584374470 | .584664325 | .584898412 |
| Cooldown | .581054834 | .581889825 | .582113580 |

Cross-domain incremental signal survives smoothing the target anchor, but the simple average wins at every size and both phases. Noise-geometry transformation worsens pooled performance relative to raw derivatives. The adjustment orthogonalizes errors only under the assumed independent homoscedastic measurement model; it also changes feature parameterization and regularization. It is not a full measurement-error correction. This is retrospective, no new family or emerging capability tested, no independent raw feature reconstruction. No paid compute.

## Independent-family acquisition lead
Official Olmo 3 training sources list run identifiers for 7B Think RL buq6ny46, 32B Think RL 29h723j6 and 7B RL Zero Math w0ql4f5r: https://github.com/allenai/open-instruct/blob/main/scripts/train/olmo3/README.md . The official source also cautions about evaluation/template provenance and historical launch scripts. All three W&B run URLs failed web retrieval in this environment; local direct network access to GitHub also failed DNS. Not evidence of a private or unavailable source generally. Need a machine-readable export of per-checkpoint held-out evaluation metrics, evaluation protocol/denominators, training step/token counts, loss, and run lineage. Treat SFT/DPO/RL separately, don't interpolate phases or equate train reward to evaluation accuracy. No numerical Olmo 3 trajectories acquired.
