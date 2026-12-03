# CrystalCoder checkpoint reconciliation and MATH500 derivative sensitivity (2026-12-02)

## New independent-architecture candidate

Frozen coordinate protocol: be3642826b96b6b022a6bb1b05103cf46cfc8f93. Acquisition workflow eef7385bcb05d5cf49ff8688bb649506e2c06751. [CI run 47029922960](https://github.com/dwtrott/intelligence-horizon/actions/runs/47029922960), job 143991971963, all steps success. Downloaded [artifact 15683870962](https://github.com/dwtrott/intelligence-horizon/actions/runs/47029922960/artifacts/15683870962); verified ZIP SHA256 97b6d78b339263650ee300e85d33371140ad4f6e218e0e933b31da6e3e660940 and inner JSON SHA256 efb75ef09defde00efd77b0b78a8639903ff84f2d77db0c686a74772aa677cfb against server and runner respectively. Two sampled budgets agreed for all five evaluation records (151 common coordinates), with no conflicting duplicates detected.

The initial exact-match gate fails for phases 2 and 3 because the public branches use phase-local numbers while evaluation logs are consistent with cumulative phase offsets. Hypothesis: add the preceding major phase's final cumulative evaluation coordinate to local checkpoint steps. Offline audit verifies exact set equality for **both** model repository aliases:

| Phase | Eval coordinates | Offset | Direct matches | Shifted matches | Candidate train/test origins |
|---|---:|---:|---:|---:|---:|
| 1 | 44 | 0 | 44 | 44 | 22/15 |
| 2 | 66 | 79721 | 0 | 66 | 36/23 |
| 2a | 16 | unresolved | 0 | not tested | 6/3 |
| 3 | 10 | 294108 | 0 | 10 | 2/1 |
| 3a | 15 | unresolved | 0 | not tested | 5/3 |

This is strong evidence for the major-phase checkpoint coordinate mapping, not proof of historic evaluation availability or physical compute. Phase 2 remains the prespecified primary trajectory, cutoff cumulative step 208721; forecast horizons range from 4387 to 18000 logged steps. No score values retained or model fit. Do not use phase 1 as fallback because it looks easier; not independent seeds. The 2a/3a stages have no matching branches under the inspected naming convention.

Training-loss sampled coordinates (4000 budget) range 25..79680, 79745..265785 and 265794..293505 for phases 1/2/3 respectively. These do not establish a validated coordinate mapping; even the apparently common phase 1 subset of 13 sampled loss steps is insufficient evidence of origin availability. The histories are sampled, not exhaustive. A difference in step counters or offsets must be investigated through source configs and logger semantics; do not use nearest-neighbor matching or fit after excluding inconvenient origins. General validation loss and physical FLOPs still missing.

The next gate is mapping training-loss coordinates using historical source or explicit checkpoint identities, and confirming benchmark evaluation publication/order and compute schedule. A separate, prespecified within-phase proxy-only analysis is possible if benchmark identity and score units can be verified, but does not satisfy the full conditional hypothesis. GSM8K is not advanced mathematics. Source: https://github.com/LLM360/crystalcoder-train and https://huggingface.co/LLM360/Crystal.

Reproduce: python scripts/crystal_offset_audit.py crystal-checkpoint-gate.zip. Two local executions byte-identical; output SHA256 7edac4fdc8c6f40a9edb165b2c43c8911077767bc4bfdb2ab52aeee1a7255d6c. Executed script blob 89f29f7515eec006ba0839245d8a6b2ce9acdb7b matches committed blob.

## Sharp sensitivity of archived mathematical precursor derivatives

No new fit or target-outcome inspection; reuse fixed 56 train and 124 7B test forecast coordinates from One-Shot RLVR. For the five equally spaced historical observations the exact local-quadratic derivative weights are v=(26,-27,-40,-13,54)/70 and a=(2,-1,-2,-1,2)/7, measured per 20 steps and per squared 20 steps respectively. Moment identities and quadratic row-space membership verified exactly. If each reported MATH500 count may differ by at most k grades (of 500), the minimum and maximum derivative are attained by independently moving each count toward the relevant endpoint of its allowed interval. Away from clipping, the sharp radii are k/500 times 16/7 and 8/7 respectively. These are deterministic sensitivity bounds, not estimates of noise or confidence intervals.

| Maximum count perturbation per checkpoint | Train velocity sign preserved | Train acceleration | 7B velocity | 7B acceleration |
|---|---:|---:|---:|---:|
| 1 | 42/56 | 42/56 | 89/124 | 85/124 |
| 5 | 15/56 | 16/56 | 15/124 | 15/124 |
| 10 | 5/56 | 7/56 | 5/124 | 5/124 |

Strict sign preservation requires the sharp interval to exclude zero. At five grades (one percentage point) only 12.1% of each derivative's test-origin signs are guaranteed stable. This does not say that five errors exist, nor that sign stability is necessary for forecasting. The audit examines a bounded perturbation model that permits coordinated adversarial error across checkpoints, not independent random grading error. It helps motivate item-level provenance and calibrated noise models before interpreting derivatives as developmental direction.

Two local executions byte-identical. Separate exact enumeration of all 32 corners for each of 1080 intervals reproduced every sign-preservation result. Independent comparison against archived test features gave maximum absolute discrepancy 3.33e-16. Input panel checksum verified. Reproduce: python scripts/math_derivative_sensitivity.py one-shot-math-transfer.zip. Output SHA256 2b5fc1cd46afab4e17bd506c0023967970284bdfb9ea76a5b9cd70da37df3f7f. Executed script blob 4d3d7bd00c0f8acdb86238e8c63cc4dbf33912ab matches committed blob.

No new held-out log loss, calibration, independent-family forecast, or genuine emergence result. No paid compute requested; standard public CPU CI and local arithmetic only. Preserve existing Qwen holdout. No tuning on these diagnostics.
