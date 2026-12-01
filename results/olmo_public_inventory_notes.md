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
