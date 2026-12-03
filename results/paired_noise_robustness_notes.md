# Shared-checkpoint forecast stress test and minimax geometry (2026-12-03)

Frozen protocol: e86079c45101ac8ee44bdf0e3ef4acdf7a66748d. Executed script: ae61b49fa4cad42f54551e46d87664f2f78b7b5c; blob f3313671e2aa415a7163afe5b4141f168f784203 matches local file. Two local runs byte-identical. No paid compute, new CI execution or new independent-family prediction.

## Results: measurement robustness of fixed Qwen transfer models

Train 56 observations from eight small runs (base-only sensitivity 28 from four), test same 124 origins from five 7B runs. Refit original fixed model only on training data. Maximum original prediction discrepancy 4.456284e-8. Test precursor perturbations shared across overlapping windows and both comparison models. Outcomes fixed. Each checkpoint can change by at most k/500, clipped to [0,1]. No new architecture or hyperparameter selected. Contrasts static minus velocity and velocity minus acceleration (positive favors additional derivative). Use exact enumeration of 5^5 run resamples; intervals descriptive.

Let a and c be the two original logit vectors, A and C their linear maps from shared precursor errors d to logits, w the fixed equal-run weights, and L the fractional Bernoulli loss. Contrast F(d)=w^T[L(a+Ad)-L(c+Cd)]. With g=grad F(0), componentwise error magnitudes r, the absolute remainder from the linear approximation is at most w^T[(|A|r)^2+(|C|r)^2]/8, since logistic loss curvature <=1/4. The sign of g selects feasible coherent low/high witnesses; the bounds are conservative, not claimed exact. Gradients verified by central differences (max gap 6.162e-13), 1224 feasible bound checks passed.

All contrasts below in units of 1e-6 log loss:
| Fit / addition | Nominal | Exact descriptive 95% bootstrap | k | Certified interval | Feasible low/high witnesses |
|---|---:|---|---:|---|---|
| pooled velocity | 311.595 | [174.349,428.515] | 1 | [242.133,381.057] | [244.007,378.323] |
| pooled velocity | 311.595 | same | 5 | [-81.800,704.990] | [-34.929,636.632] |
| pooled velocity | 311.595 | same | 10 | [-590.403,1213.593] | [-402.872,940.112] |
| pooled acceleration | -835.043 | [-1092.871,-535.770] | 1 | [-885.466,-784.620] | [-877.947,-793.320] |
| pooled acceleration | -835.043 | same | 5 | [-1249.342,-420.744] | [-1061.359,-638.232] |
| pooled acceleration | -835.043 | same | 10 | [-2069.104,399.017] | [-1317.154,-470.954] |
| base-only velocity | 21.080 | [-68.596,105.810] | 1 | [-0.875,43.034] | [-0.695,42.764] |
| base-only velocity | 21.080 | same | 5 | [-93.183,135.342] | [-88.702,128.596] |
| base-only velocity | 21.080 | same | 10 | [-218.673,260.832] | [-200.747,233.844] |
| base-only acceleration | 123.821 | [-543.739,1106.426] | 1 | [82.123,165.519] | [83.972,162.841] |
| base-only acceleration | 123.821 | same | 5 | [-129.942,377.585] | [-83.729,310.614] |
| base-only acceleration | 123.821 | same | 10 | [-496.888,744.531] | [-312.035,476.645] |

Thus pooled velocity is robust to one score unit under this bounded test-error model, but a coherent perturbation of five units reverses it; base-only velocity can reverse with one. Pooled acceleration remains harmful for all perturbations of up to five units. No evidence that actual errors have these adversarial signs or magnitudes; outcome-dependent stress witnesses are not forecasting features. Both cohorts share Qwen ancestry and the previously inspected test set. No actual validation CE or physical compute controls. Neither model beats persistence nominally.

For the pooled low velocity witness at k=5, static vs velocity log loss .541712494 vs .541747422, Brier .178107224 vs .178114459, signed bias -3.6645 vs -3.5501 pp. For the base-only low velocity witness k=1, log loss .539066218 vs .539066914, Brier .177195416 vs .177195817, bias -.1728 vs -.1136 pp. Full JSON includes both witnesses' metrics for all scenarios.

## Score-blind geometry: a minimax lower bound even for nonlinear estimators

Let X have rows (1,t,t^2/2) evaluated at the five observed coordinates, and m=(0,h,h^2/2). A linear estimator of quadratic change must satisfy X^T w=m. The smallest possible bounded-error gain is min ||w||_1 subject to that constraint. LP dual: max m^T b subject to ||X b||_infty<=1. For any estimator (including nonlinear), choose the two true quadratic curves with coefficients +/-epsilon b and errors that cancel observations to zero. Their true changes differ by 2 epsilon m^T b; at least one estimation error is at least epsilon m^T b. Hence the dual optimum is a minimax lower bound over unrestricted quadratics; the primal estimator attains it. Probability constraints or bounded curvature could alter this result. 

| Frozen CrystalCoder Phase 2 split | n | Least-squares gain range | Optimal minimax gain range |
|---|---:|---|---|
| training | 36 | 4.739323..12 | 4.666667..10.5 |
| held out | 23 | 2.347051..34.285714 | 2.2..30 |

Worst test origin 229721, destination 247721, normalized history [-4,-3,-2,-1,0], h=6: optimal weights [6,0,-15,0,9]; dual polynomial 1+2t+t^2/2. Dual value 30. A hypothetical 0.2 percentage point bounded measurement error entails at least 6 pp worst-case change error even for the optimal estimator over unrestricted quadratics. Max primal/dual gap 8.88e-16, moment error 3.55e-15, dual feasibility violation 8.88e-16. No CrystalCoder scores inspected. Realized horizon used only in retrospective geometry diagnostics.

## Reproduction

From repository root, reconstruct One-Shot panel with scripts/one_shot_panel_archive.py and predictions with scripts/one_shot_math_transfer.py fit (see results/one_shot_math_transfer_notes.md), then package files as one-shot-math-transfer.zip with the two JSON files at archive root. Original input archive SHA256 2d6459ad9048727483072fed3979c94009459d584c563ad4e94802e13cc4d35f. For geometry obtain [coordinate artifact](https://github.com/dwtrott/intelligence-horizon/actions/runs/47029922960/artifacts/15683870962) and run scripts/crystal_geometry_audit.py to generate crystal_geometry_audit.json, SHA256 e0de8dc165b79c5a90bc07ae413e9cd06d16377992cbe0b8e4c40896a4a37b75. Then run:
```
OPENBLAS_NUM_THREADS=1 python scripts/paired_noise_robustness.py one-shot-math-transfer.zip crystal_geometry_audit.json paired_noise_robustness.json
```
Exact local output SHA256 28665a05a5b9d968e4b78e9b79c78fd9969c0c5162814a3b3b0adc95ab336c63, full JSON attached to research response. Archive byte hashes may vary with packaging and numerical build.

## Next gate
Stop tuning on previously examined Qwen outcomes. Need fresh independent checkpoint evaluations with validated timing, actual loss and compute. For CrystalCoder, a separately frozen checkpoint-order-only partial-control pilot is possible if loss alignment cannot be established, but cannot answer the full controlled hypothesis. Require item-level repeated evaluations or continuous likelihoods to estimate noise and a horizon specified at origin. No empirical emergence claim. No paid compute.
