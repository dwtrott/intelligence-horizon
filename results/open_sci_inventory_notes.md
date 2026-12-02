# Open-sci-ref 0.01 candidate acquisition, 2026-12-02

Sources: https://laion.ai/blog/open-sci-ref-001/ ; https://arxiv.org/abs/2509.09009 ; https://huggingface.co/datasets/open-sci/open-sci-ref-0.01-logs/commit/f86ebfa5c025c864a96a141b9407fee4083d472d .

The publisher reports a Llama-derived dense architecture, 4 nominal model scales (0.13, 0.4, 1.3, 1.7B), eight datasets at 300B tokens, with 11 downstream evaluations per intermediate checkpoint. This is a potential independent pretraining family, not an advanced mathematics dataset. Published qualitative trends are known.

## Verified acquisition

- Pinned upstream archive revision f86ebfa5c025c864a96a141b9407fee4083d472d, expected and CI-verified SHA-256 8abfde159e8a6c0433a2d00af617e498ce628b55deedcea32f8c66af1d3ef8f8.
- https://github.com/dwtrott/intelligence-horizon/actions/runs/46844280806 (completed successfully); artifact https://github.com/dwtrott/intelligence-horizon/actions/runs/46844280806/artifacts/15586211757 .
- Downloaded artifact ZIP independently matched the service's digest ba699aca6d6aaa108399c88be84ffb4684498f32137d3b0c0752ab06596fe3b6. Its inventory JSON SHA-256 is c3bb0b5e6eedb38babcea7018d3de06bae3183786e205096de46d12b81f51685.
- 44,177,653 compressed bytes; 715,020,532 uncompressed regular-file bytes; 406 regular files (405 .out, one .sh). No filenames match eval or harness (case insensitive).
- Local filename audit: match open-sci-ref_model-(0.13b|0.4b|1.3b|1.7b)_data-<dataset>_tokenizer-GPT-NeoX_samples-300B_ at start of basename, case-normalize dataset. 130 matching files, covering all 32 nominal scale/dataset cells. Counts below are file counts, not independent runs; conversion jobs and restarts may share one configuration. No scores or numerical training outcomes were exported.

| Scale | C4 | CommonCorpus | DCLM | FineWeb-Edu | HPLT | Nemotron | Pile | SlimPajama |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.13B |2|1|5|1|1|2|1|1|
| 0.4B |3|1|2|1|1|2|1|1|
| 1.3B |6|1|3|1|1|1|1|3|
| 1.7B |43|10|6|7|3|6|5|7|

The absence of explicit evaluation filenames is not proof of absent scores in logs. The separate marker and model-revision tree gate (workflow open-sci-schema.yml, run 46844487701) checks availability without exporting numerical outcomes. No model weights downloaded. Local direct network acquisition failed DNS. No paid compute requested; existing public CI workflows also trigger on PR updates.

## Candidate design (not yet a frozen coordinate manifest)

The publisher explicitly attributes the steeper benchmark trajectories around 240B tokens to the planned WSD cooldown. A derivative-only model can confound an optimizer intervention with capability acquisition. Use the schedule as a known-at-origin covariate in every fitted baseline and treat constant-LR and cooldown-crossing horizons separately. Compute 6NT only as an approximation, not measured FLOPs. Use validation cross entropy only if definition and split match across runs. Otherwise label training loss separately. Reject unidentified restarts, conflicting duplicates and ambiguous checkpoint-to-token mappings.

If actual scores are located, primary target ARC-challenge 10-shot acc_norm; candidate precursor ARC-easy 10-shot acc_norm, PIQA 10-shot (verify metric) and OpenBookQA zero-shot (verify metric). No task is established as causal prerequisite. Freeze metadata-only exact run identities, shot/metric/sample conventions, origin/end coordinates, fold assignment, and missingness before fetching score values. Proposed primary fit uses outcomes at or before 150B tokens on training sizes/datasets, with 20B token horizon and +/-2B matching tolerance. Evaluate unseen size and unseen corpus jointly, report pre-cooldown origins 180-218B separately from cooldown-crossing/within-cooldown origins 222-280B, requiring actual end coordinate and known schedule. Do not mix 1T runs, alternative LR variants, or 50B runs into this primary panel. Use a shared schedule-aware baseline, persistence, target history, static precursor, then first and second derivative additions with one-sided local polynomial fits and coefficient noise diagnostics. Report per-scale and per-corpus loss/calibration, disjoint-window sensitivity, and descriptive clustered uncertainty. Do not derive observations from chart pixels or published fitted curves. If insufficient support, report infeasibility instead of relaxing after seeing outcomes.

Next gate: confirm actual repeated downstream score records, aligned loss and token coordinates, and stable task definitions. No new held-out forecast scores or emergence claims at this stage. If unavailable, request the authors' underlying evaluation tables, rather than re-evaluating models on paid compute.
