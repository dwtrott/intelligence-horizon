# Olmo 3 public monitoring inventory (2026-12-01 UTC)

The anonymous GraphQL metadata probe at commit 1e59eb36b5f41028a0ac218e49df7c33871b9a89 completed successfully in [run 46571607529](https://github.com/dwtrott/intelligence-horizon/actions/runs/46571607529), job 142383848609. The decoded job log reports:

- Olmo-3-1025-7B: accessible, 39 runs.
- Olmo-3-1125-32B: accessible, 69 runs.

[Raw inventory artifact](https://github.com/dwtrott/intelligence-horizon/actions/runs/46571607529/artifacts/15450398430), ID 15450398430. These are public project run records, NOT 108 independent training trajectories, and neither summary keys nor job success establishes access to scored histories. Outcome values were not inspected. No paid compute or model inference.

The updated inventory at c7830b67f6f1b1cbd9b4878893801583b79c8cc7 requests run state/group/job type, history key names, history line counts and reported last step, without storing scores. Its execution is not yet verified as of writing.

## Selection and split guardrails, before outcome access

- Map run IDs to official training scripts, stages, checkpoints, token counters and parent/resume lineage using https://github.com/allenai/OLMo-core/tree/main/src/scripts/official/OLMo3. Exclude ablations, failed/duplicate logging jobs and evaluation-only runs from the primary training trajectories unless explicitly mapped to checkpoints. Do not treat a restart as an independent trajectory.
- Primary analysis: homogeneous stage-1 base pretraining; 32B midtraining ingredients, soups and long-context stages are separate interventions, not a smooth continuation. Do not join across phase changes to estimate derivatives.
- Freeze exact history key mapping, units, sample denominators, run IDs, token horizon and cutoffs in a manifest before reading held-out score values. Prefer free-response GSM8K / MATH where consistently evaluated; AIME is secondary (small sample). No aggregate math score may be a predictor if it contains the target task. Record absent benchmarks as missing, not zero.
- Use unsampled rows where available, acquire sparse metrics separately rather than assuming coincident logging steps; join by verified checkpoint identity or common global token counter, never by nearest future score. Do not infer evaluation coverage from history line counts. No centered smoothing or interpolation across a forecast origin.
- Candidate external test: fit on early 7B checkpoints; use 32B pretraining as held-out trajectory, and withhold a later token window on 7B as separate within-trajectory evaluation. Choose numerical cutoffs by checkpoint availability only, and publish before scores are opened. If task protocols are incompatible across families, do not claim coefficient transfer. Report per-trajectory calibration and losses against persistence and target trend; two nominal sizes cannot support a reliable family-level uncertainty interval or scale slope.
- Preserve .40/.50 first sustained crossing criteria (two consecutive observed above-threshold assessments). Censor incomplete horizon windows; no retrospective threshold tuning. Do not fit an emergence model unless the existing minimum trajectory/class feasibility gate is met. A 7B/32B pair alone cannot meet that gate; treat events as feasibility evidence and seek additional independently trained models.

## Verified history-key inventory

The second inventory completed successfully in [run 46577200944](https://github.com/dwtrott/intelligence-horizon/actions/runs/46577200944), job 142402556789, artifact [15452697625](https://github.com/dwtrott/intelligence-horizon/actions/runs/46577200944/artifacts/15452697625). Parsing the JSON records in the decoded job log (each record prints up to 100 matching key names) gives:

| Project | Stage-1 records with logged candidate keys | ARC-Challenge keys present | Minerva MATH-500 gold-answer BPB v2 present | train/CE loss present |
|---|---:|---:|---:|---:|
| 7B | 31 | 14 | 14 | 17 |
| 32B | 41 | 33 | 33 | 8 |

Counts are run segments, not distinct trajectories or checkpoint observations. The full inventory artifact contains untruncated key names; the job log is capped, so absence of GSM8K or free-response MATH from this log is NOT evidence of absence. Reported history last steps reach 1,413,814 for 7B and 678,999 for 32B among ARC-key-bearing runs. These are logging step metadata, not verified comparable token counts or evaluation coverage.

Candidate proxy endpoint: exact key `eval/downstream/arc_challenge_test_mc_5shot_fast (accuracy v2)` (do not combine with non-v2). Candidate mathematical precursor: `eval/downstream/basic_skills_arithmetic_rc_5shot (log soft loss v2)` (negative sign when interpreted as skill), pending verification of common protocol. Gold-answer `eval/downstream/minerva_math_500_gold_bpb_0shot (BPB v2)` is a teacher-forced compression metric, not free-response solve rate, and cannot be used to certify math emergence. Train CE loss must be labeled training, not held-out loss; look for a comparable fixed validation loss separately. No score values read or accuracy reported in this inventory.
