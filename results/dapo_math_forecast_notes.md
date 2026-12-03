# DAPO mathematical forecasting: verified results (2026-12-01)

Frozen protocol f4f9786bfbe890fe18947f386e360e1292cb18c5. Final implementation 912e073bcee954ca0db828c0f6c149c1984f1021. Corrected Actions run [46690967638](https://github.com/dwtrott/intelligence-horizon/actions/runs/46690967638) passed acquisition, replay and byte comparison. [Artifact 15512080519](https://github.com/dwtrott/intelligence-horizon/actions/runs/46690967638/artifacts/15512080519) downloaded and checksum verified:
- ZIP SHA256 553336142a8207b1b6e4a6b1ebc96284cc97db42034d8aa41952b29e96a2ac4b
- dapo_raw.json SHA256 13cc9fc7f5bc17fca75c2f182bd4e37c711ceec7d0cc64a6d2b0b1c3c81c353c
- dapo_results.json SHA256 afa27b1828cfe00a6e99e2a148bbd5fb87ed10b24865fa2ef0526a9b1b6f6a41
- Local independent reimplementation executed twice, byte-identical local output and exact agreement with every final CI prediction. Checked calibration bin counts. First CI run 46690794313 inadvertently included four source origins 20..35, contrary to the frozen lower limit 40; its target-shape results are superseded. Corrected only the predetermined cutoff, not hyperparameters. Raw inputs identical in both runs.

Fractional held-out log loss, lower better:

| Model | Cross-task AIME (14 train,15 test) | Same-target shape (33 train,69 test; equal run weights) |
|---|---:|---:|
| Persistence | .671102316 | .666280739 |
| Mean increment | .671752663 | .665238471 |
| Target only | .671032617 | .665039862 |
| Target + step (+ logged tokens for shape) | .684617552 | .664669200 |
| History | .684074330 | .665841792 |
| Static auxiliary | .673424222 | .666483384 |
| Velocity | .672849339 | .666422960 |
| Curvature | .672854884 | .666264187 |

GPQA level improves over a poor AIME history/step baseline, and velocity adds .000574883 (nonoverlap .000506520), but neither beats persistence or target-only. Curvature is slightly adverse. Cross-task velocity bias +3.301 pp versus persistence +.583 pp. Shape curvature improves over velocity in each trajectory, but is worse than the strong target/step/token baseline. Static shape worsens history in all three trajectories. Shape baseline squared error .001560344 and bias -1.111 pp; curvature .002324940 and -1.267 pp. Per-run nonoverlap and calibration archived; each holdout has only one full three-horizon block, so the prespecified uncertainty interval is unavailable. No claim of statistical significance.

Threshold feasibility (counts over full histories, not held-out event forecasts): early AIME 40%: 23 eligible origins, 2 confirmed crossings (250,310), 50%: 41 eligible, 0 crossings. Modern 32B 40%: 47 eligible, 2 crossings (255,290); 50%: 83 eligible, 3 crossings (410,430,470). 7B and MoE: zero at either threshold. Re-crossings are not independent novel capabilities. No event classifier. Shape feature is a statistic of the same target distribution, not an independently evaluated prerequisite. No verified general corpus loss, token proxy is not FLOPs, sample dependence and run-level protocol equivalence unresolved, no universal scale law. No paid compute.

Prior cadence factorial and coordinate audit independently verified [run 46682548178](https://github.com/dwtrott/intelligence-horizon/actions/runs/46682548178). Both downloaded ZIP digests match GitHub. Local and CI cadence result JSON differ at floating-point roundoff only: 37,574 numeric entries compared, max absolute difference 2.84217e-14; all nonnumeric content and structure agree. Do not claim byte identity across environments. Coverage audit confirms six legacy DAPO runs have 85 aligned AIME/GPQA logging points total (longest 45), five modern runs have 270 aligned target/best2 points, DeepScaleR has target only. Same-named legacy segments not combined. Modern ablation segments excluded. Next priority: new independently assessed mathematical benchmark trajectories and sustained threshold events with more independent lineages; acquire per-problem responses where possible to distinguish threshold re-crossing noise from persistent gains.
