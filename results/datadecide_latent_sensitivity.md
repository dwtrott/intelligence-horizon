# Causal latent precursor sensitivity — 2026-12-03

Protocol 94f28c0f867ceb2b12200f096b002ac63d86801d; implementation 9496aad70eed87dcb529f3232e7e182a05400353. Same 352 fitting and 117 held-out origins, 29 and 9 trajectories, as the authenticated controlled run. This is retrospective, not independent confirmation.

| Model | Log loss | Brier | Calibration bias (percentage points) | Unseen-size log loss |
|---|---:|---:|---:|---:|
| Historical mean | .456105063 | .141292274 | -.295726 | .456105063 |
| Persistence | .457244995 | .141608547 | -.256410 | .457244995 |
| Controls | .456501212 | .141401846 | -.391558 | .456775641 |
| Raw static | .456602299 | .141429522 | -.351291 | .456853396 |
| Raw velocity | .456750040 | .141470637 | -.495678 | .457002837 |
| Raw acceleration | .456817386 | .141489385 | -.557498 | .457184454 |
| Smoothed level | .456729894 | .141465117 | -.374086 | .457051180 |
| Smoothed velocity | .456866141 | .141502802 | -.543713 | .457191550 |
| Smoothed acceleration | .456867537 | .141503163 | -.544829 | .457205441 |

Tuning uses four past points to predict fifth precursor observation in fitting cohort only. Penalty pairs (10,1), (1000,1000), (1000,.1), in archived precursor column order. MSE .0002231334, .0002283982, .0005064573 vs unpenalized .0015069057, .0016216077, .0034478464: 85.2%, 85.9%, 85.3% reduction. These are tuning errors on reused training histories, not out-of-sample gains. Unseen-size pairs (10,10), (1000,1000), (1000,.1).

Paired 20,000-replicate descriptive run intervals, units 1e-3 log loss improvement:
- Smoothed level over controls: -.228683 [-.491939,-.006298].
- Smoothed velocity over level: -.136247 [-.260761,-.013794]; 3/9 improve. Broad corpus interval [-.283299,.004761].
- Smoothed acceleration over velocity: -.001395 [-.013584,.009640]; 6/9 improve. Broad corpus interval [-.013283,.013193].
- All smoothed precursor features over controls: -.366325 [-.708969,-.067751]; broad corpus [-.743561,-.095101].
- Unseen-size velocity: -.140370 [-.256576,-.055371]; 1/9 improve.
- Unseen-size acceleration: -.013891 [-.031168,.004209].

Neither smoothed derivative model improves controls or mean. Smoothing alone does not rescue the hypothesis here. Penalty grid boundary selections indicate some curves favor very strong shrinkage. Standardizing derivatives for the forecasting model can undo simple amplitude shrinkage; this tests the information in the smoothed features, not suppression of their regression weights. No independent family, latent measurement validity, or first emergence claim. Related runs and two broad corpora limit uncertainty; history windows overlap. Compute estimated, not measured.

Reproduce: download GitHub Actions artifact 15765220501 (ZIP SHA256 21399dbeed157b16bce5f1bf28099f89361cc71f45e5b657a7f6e532b701b4af), then `OPENBLAS_NUM_THREADS=1 python scripts/datadecide_latent_sensitivity.py artifact.zip > results.json`. Two actual local runs byte-identical, output SHA256 24ec9e72d8e0cacf9b6e38ec83729f4dfc7b07e11cee66c89d7eed7adabf98c4; committed script blob dc35e68fef0efd231a32dce9540682f60a0b98db matches executed file. Raw log-loss max discrepancy 1.81e-10; max fit gradient 3.30e-17; 2,520 prefix perturbation checks passed. No new CI or compute purchase. Input ZIP is a time-limited upstream CI artifact; preserve a durable copy.
