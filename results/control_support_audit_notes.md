# Origin-time control coverage audit (2026-12-02)

No fitting or outcome-driven selection. The audit reconstructs the five-observation, 40-step horizon cohort using the archived coordinate panel, intersects the two sampling-budget coordinate sets, and excludes reported conflicting coordinates. Independent set comparisons against the prior archived scale-transfer forecasts and event training coordinates were exact (124/124 and 56/56 respectively). Two local executions produced byte-identical JSON. The committed script's blob SHA is 48738c63a8dbbde5681921fea3e7d07079edf0bf, matching the executed file.

| Cohort | Origins | Runs | Same-step actor loss + balanced_max | Strictly prior joint coordinate within 20 steps | Timestamp coordinate | Every prior balanced_max coordinate |
|---|---:|---:|---:|---:|---:|---:|
| 1.5B train | 56 | 8 | 7 (1 run) | 7 (1 run) | 56 | 35 (5 runs) |
| 7B test | 124 | 5 | 64 (1 run) | 64 (1 run) | 124 | 111 (4 runs) |
| Additional small-model later destinations (not a new holdout) | 419 | 8 | 62 (1 run) | 62 (1 run) | 416 | 223 (5 runs) |

A complete-case fit with the available proxies would collapse training support to one run, so reject it as evidence of cross-run or scale-general conditional prediction. No new log loss or calibration claim. Missingness is sampled-history support, not proof the upstream data never existed. Actor loss is an RL optimization quantity, and balanced_max is not total tokens or physical FLOPs, even if every coordinate is present. The timestamp *coordinate* does not recover the timestamp value or demonstrate live availability.

## Source inspection

The public One-Shot RLVR trainer `verl/trainer/ppo/ray_trainer.py` (Git blob cf6b7afb499c07296b9bc702e131259bfea659d8, fetched 2026-12-02) computes the actor update, calls validation synchronously, merges validation metrics, then logs the combined metrics with `step=self.global_steps` before incrementing the step (lines 1133–1168). Validation aggregates by source at lines 748–753. Source: https://github.com/ypwang61/One-Shot-RLVR/blob/main/verl/trainer/ppo/ray_trainer.py . This supports the logged-step interpretation for this code version but is not proof of the historical run revision or actual wall-clock availability. Final validation is a separate path (1170–1178); do not assume identical ordering there.

## Independent pretraining acquisition

The Amber and Crystal model cards link public W&B projects; Marin's retrospective links the stanford-mercury/marin project. See https://huggingface.co/IFM/Amber , https://huggingface.co/IFM/Crystal , https://github.com/marin-community/marin/blob/main/docs/reports/marin-8b-retro.md . Metadata-only screening workflow added separately. Marin's batch schedule, changing mixtures and shared checkpoint ancestry must be accounted for before calculating compute-normalized derivatives or treating stages as independent runs. These sources are general capability prospects, not yet advanced mathematical panels.

## Reproduction

Run `python scripts/control_support_audit.py /path/to/archived-inputs > control_support_audit.json` with one-shot-coordinate-gate.zip, one-shot-math-transfer.zip and one_shot_event_gate.json from the previous authenticated archives.

Input member SHA256:
- coordinate JSON: 14f43e5f71192eb74f22727f76487d54f94a271ab721d4b4b4bb7534511fad13
- panel JSON: 8a9f7652b2925a5048e8b090ea587fff317d580007d05d8e5c68784afc7c14e0
- event JSON: c773a25541a2ecb507aa2112aa80d9f0af6909bf46b1011c88629fa360aed10b

Output SHA256: 409e3c6d86398a40a37f53c40708614b437d219a55df12bcb923f2719f2327e4. No paid compute used. Preserve the frozen 7B evaluation coordinates; do not relax the cohort to make a proxy result appear favorable.
