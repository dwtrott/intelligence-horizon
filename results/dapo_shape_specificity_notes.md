# DAPO shape specificity: executed 2026-12-01

Protocol e2224dd416fbd72e6582e79c66e203e5a187caab, implementation 81d8df05e85a74064b10f64e57fb82dfc97d9e3b. Git blob 457aed6febd447b1e5b050e96e3e66bb25a7adf6 matches executed local script exactly. Two actual local runs yielded byte-identical JSON (SHA256 616da5b3fd1da145fe22e9a425ca88aa3457e638346b1ebe2ed7cb7a3c53c412). Reproduce using previous verified artifact 15512080519 (run 46690967638), inputs dapo_raw.json and dapo_results.json:
```
python scripts/dapo_shape_specificity.py dapo_raw.json dapo_results.json dapo_shape_specificity.json
```
Same 33 training/69 test origins. 15 candidate models; 9 purged internal validation origins (160..200, step 5). No hyperparameter adjustments. Exact numerical derivative identity verified to max absolute error 1.002e-14. For the fixed linear causal derivative operator D, Dg=2Dy-Dx-D(y²), so the constrained model adds no independent information over the expanded terms; it encodes a coefficient restriction / inductive bias.

| Model | Held-out log loss | Squared error | Bias |
|---|---:|---:|---:|
| shape + velocity | .663819213 | .001134038 | -.008946578 |
| shape + curvature | .664128021 | .001271871 | -.011935125 |
| step + compute proxy | .664669200 | .001560344 | -.011110796 |
| static shape | .664971515 | .001687376 | -.014041580 |
| target history | .665841792 | .002110114 | -.014146390 |
| persistence | .666280739 | .001961023 | -.022316110 |
| target nonlinear + curvature | .666305255 | .002350815 | -.014309257 |
| target nonlinear + velocity | .667054747 | .002716137 | -.016560533 |
| expanded + velocity | .667310565 | .002841256 | -.014690657 |

Shape velocity beats expanded velocity by .003491352 macro log loss (nonoverlap .003256964, per-run range [.000888745,.008277078]); beats target-nonlinear velocity by .003235534 (nonoverlap .003101529, range [.000585844,.008135562]). Against step_compute, shape velocity gains .000849987 (nonoverlap .000590921, run range [-.000258414,.002411013]); fails on MoE. Curvature worsens shape velocity by .000308808, or .000811147 nonoverlap. These ranges are descriptive, not CIs.

Purged training-only selection chooses **persistence**, internal loss .671535841, versus .672510844 step_compute and .675111191 shape_velocity. Thus the attractive outer result would not have been selected by this training-only procedure. Do not claim prospective improvement; folds overlap and all training from one trajectory. The result remains exploratory because outer outcomes informed the original shape representation. No general validation loss or FLOPs. Same-target auxiliary, not an independent precursor. No independent family replication or new emergence claim. Full local JSON includes predictions, calibration bins, individual folds, comparisons. No paid compute. Raw-item access remains blocked in local execution (DNS unavailable; web directory fetch failed); bounded public-CPU schema probe is the next gate.