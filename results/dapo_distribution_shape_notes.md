# DAPO distribution-shape audit, executed 2026-12-01

Protocol 5b8d07e46778c6dcf3f07fc05a8e69e6e2aaff7f; implementation 86e7b4123fa6259bff53a21c686d99e77f23c498. Local Git blob 7368e2302a801b456bab69900b0e827814b1a89c exactly matches fetched repository blob. Two actual local runs byte-identical, output SHA256 42d6726b16e9c946c0d505c542cf65c7d7f51ed3675822451c09c0aaf7a7b3a0. Eight reused baseline prediction vectors match the previous verified archive exactly (max absolute error 0). No new CI claim.

Reproduce using dapo_raw.json and dapo_results.json from [previous verified artifact](https://github.com/dwtrott/intelligence-horizon/actions/runs/46690967638/artifacts/15512080519), hashes 13cc9fc7f5bc17fca75c2f182bd4e37c711ceec7d0cc64a6d2b0b1c3c81c353c and afa27b1828cfe00a6e99e2a148bbd5fb87ed10b24865fa2ef0526a9b1b6f6a41 respectively:

    python scripts/dapo_distribution_shape.py dapo_raw.json dapo_results.json dapo_distribution_shape.json

33 train, 69 held-out origins, equal run weights, 40-step horizon. Origin-only derivatives; same frozen split, raw observations, ridge and epsilon as previous work. 150 aligned checkpoints; zero moment feasibility violations (tolerance 1e-12). This does not establish estimator equivalence. No new data values invented.

| Model | Log loss | Squared error | Bias |
|---|---:|---:|---:|
| History + shape + velocity | .663819213 | .001134038 | -.008946578 |
| Step/tokens + shape + velocity | .663892759 | .001176012 | -.007534028 |
| History + shape + curvature | .664128021 | .001271871 | -.011935125 |
| Step/tokens + shape | .664398985 | .001428902 | -.011026988 |
| Target + step + tokens | .664669200 | .001560344 | -.011110796 |
| History + shape | .664971515 | .001687376 | -.014041580 |
| Target only | .665039862 | .001733079 | -.014959259 |
| Step/tokens + shape + curvature | .665206398 | .001813470 | -.012604448 |
| Mean increment | .665238471 | .001632594 | .004631700 |
| History | .665841792 | .002110114 | -.014146390 |
| Raw best2 + curvature | .666264187 | .002324940 | -.012670548 |
| Persistence | .666280739 | .001961023 | -.022316110 |
| Raw best2 + velocity | .666422960 | .002402154 | -.012215415 |
| Raw best2 | .666483384 | .002432682 | -.012639965 |

Paired effects (positive favors second model), ordered runs 0qjd0wap, 2tm54kh5, ow47vvon:
- history -> history+shape: +.001819130, +.000215153, +.000576549.
- shape -> velocity: +.002697291, -.000031545, +.000791161; nonoverlap (5,6,4): +.002413023,+.000325086,+.001668610.
- velocity -> curvature: -.000538758,-.000038522,-.000349143; nonoverlap -.000435543,-.000952540,-.001045359.
- step_compute -> history+shape+velocity: +.002411013,-.000258414,+.000397363.
- persistence -> history+shape+velocity: -.001733168,+.001664353,+.007453394.
The best macro model improves on step_compute by .000849987 and persistence by .002461526, but fails against the strong baseline on one run and persistence on another. Run-specific ranges are descriptive, not population CIs. The full local JSON contains per-run five-bin calibration and predictions; only compact results and reproducible code committed here. Reusing previously inspected outcomes makes this exploratory. g=2y-x-y² contains no independent information beyond x,y; gains can be due to functional basis and ridge geometry. The shape feature is same-target, not independently assessed prerequisite. General loss unavailable, tokens not FLOPs. No claim of generalization or novel emergence.

## Measurement and next dataset
Current verl code (https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/metric_utils.py) computes best@N by with-replacement bootstrap within prompt. Historical DAPO revision not established. For true pass@2 and independent draws, g=Var_i(p_i); for an exact empirical bootstrap, g=Var_i(phat_i), up to Monte Carlo error in the actual logging. For N uniformly weighted independent items with m independent Bernoulli draws per item, E[Vhat]=V+(1-1/N)*mean[p_i(1-p_i)]/m. Hence an unbiased correction under these assumptions is Vhat - (1-1/N)*mean[phat_i*(1-phat_i)]/(m-1). Do not apply without verified m and exact empirical moments. Finite pass@k aggregates identify moments of failure probability but not matched item transitions.

Found a more informative public source: https://huggingface.co/datasets/hendrydong/reinforce-ada-raw-eval/tree/main (48.6 GB; pin 60221d1033262a41896415e41fff07b5205490c5). Verified directory grpo_n8/minerva_math/global_step_250 contains merged_data_score.jsonl (~35.9 MB), merged_data.jsonl (~35.8 MB), pass_at_k.json (~2.26 KB) and record.txt. No raw item outcomes accessed. Next gate: inspect schema using a capped streamed read of a training-only checkpoint, verify stable problem IDs and binary verifier scores, then freeze item-paired outcome and sample handling before accessing held-out checkpoints. Avoid bulk download or paid compute. Paired item-level inference may distinguish genuine durable gains from aggregate threshold noise, but no new events established here.
