# Fixed-prediction format-label sensitivity — December 3, 2026
Refs #1, #2, #5. Protocol d8c83c5fa48d87b1c850b3c4f5b10445d536ec3f; executed implementation c6c549530e02947ebf6eecddf16a069b1eca4976. Local Git blob 189d9c23b8d81469c90af11acc52c69a32336c13 independently matches fetched repository blob. Two local Python executions were byte-identical; output SHA256 51e2f8e443d77c867ac9b06522b73948e798932650172316f279d1b11b81ce57. No model fit or new inference. Reproduce: python scripts/premem_label_sensitivity.py premem_three_point.json premem_horizon_diagnostic.json results.json (input SHA256 enforced in script; original first file from Actions run 47110301477 artifact 15720204635, second from matched-horizon archive commit 1adeb5276e3511a50688678ed66ca292290c2efc). 

Assume recognized answers' labels are correct; any subset of unrecognized answer entries may be correct. For count c correct, u unrecognized, N total, latent fraction lies in [c/N,(c+u)/N]. For fixed probabilities p,q, paired fractional log loss difference is affine in y with slope log(q/(1-q))-log(p/(1-p)). Select the sign-dependent endpoints for sharp aggregate bounds. The minimum integer relabeling needed to reverse a nominal sign is obtained by allocating corrections to the largest adverse per-entry slope first, with each checkpoint's unrecognized count as capacity. Exchange argument: no other allocation with the same number of corrections can move the contrast further. Script verifies joins, weights, archived nominal contrasts, affine endpoint identity, reversal witness and last greedy unit minimality. These are separate-horizon sensitivity bounds, not confidence intervals or joint cross-horizon claims.

Four common origins across two previously inspected runs, 100000 answer entries per horizon, 8249 unrecognized at 156 steps and 6583 at 312 steps. Repeated samples are not independent.

| Horizon | Contrast | Nominal (1e-6) | Sharp bounds (1e-6) | Minimum relabeled entries for reversal |
|---|---|---:|---|---:|
|156|controls minus static|0.0449223|[-6.496222,4.433935]|21|
|156|static minus velocity|2.237166|[-1.384254,65.140641]|1256|
|156|velocity minus acceleration|1.263904|[-37.579548,95.466165]|92|
|156|persistence minus acceleration|285.549041|[285.549041,5450.283780]|impossible|
|312|controls minus static|-0.184618|[-5.156325,3.167903]|101|
|312|static minus velocity|7.595301|[4.221606,53.032037]|impossible|
|312|velocity minus acceleration|8.551359|[-26.390671,76.155846]|622|
|312|persistence minus acceleration|610.333262|[610.333262,4768.552038]|impossible|

Matched-horizon velocity advantage survives arbitrary admissible relabeling of unrecognized destination answers with predictions fixed. Acceleration advantage does not: 622 of the 1893 unrecognized entries in the quarter-data run at step 936 suffice, 9.45% of all unrecognized destination entries. No claim these answers actually are correct. All models continue underpredicting; full model calibration bias bounds in percentage points [-8.506764,-0.257764] (156), [-7.375764,-0.792764] (312). Bounds do not include regrading recognized answers, changing origin features, fitting latent targets, or generalizing beyond two trajectories.

## Acquisition follow-up
Ai2 official DataDecide archive https://huggingface.co/datasets/allenai/DataDecide-eval-results/blob/main/README.md documents 1,410,750 rows, 25 corpora, 14 sizes and per-checkpoint tokens, compute, task, seed and metrics; https://huggingface.co/datasets/allenai/DataDecide-eval-instances documents cloze scoring and item-level coverage. This is a promising scale/seed transfer design for general reasoning proxies, not advanced math. Need actual loss alignment, provenance of compute, run-level completeness and frozen splits before acquiring scores. The public Olmicro PDF https://allenai.org/papers/olmicro confirms a training-log link on page 1 but the extracted link destination is still missing; local direct download failed DNS resolution. Neither new panel has been acquired in this run. No paid compute. No new confirmatory forecast claimed.
