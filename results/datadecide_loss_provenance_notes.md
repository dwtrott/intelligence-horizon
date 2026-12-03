# DataDecide: validation loss found; run-identity gate restricts scale transfer (2026-12-03)

Refs #1, #2, #5. The prior DataDecide external proxy backtest is already archived at results/ci_datadecide_external.json (342 fit origins, 147 held-out origins, seven nominal test sizes). It lacked a generic loss covariate; all-feature log loss 0.5196283 versus persistence 0.5192818. This is not a new backtest.

## New executed audit

Pinned upstream [validation perplexities](https://github.com/allenai/DataDecide/blob/68abc496587935b7211e9894206e78f15d535832/perplexity_metrics_by_group.csv), [run map](https://github.com/allenai/DataDecide/blob/68abc496587935b7211e9894206e78f15d535832/release/matched_runs_by_s3.json), [export code](https://github.com/allenai/DataDecide/blob/68abc496587935b7211e9894206e78f15d535832/release/find_wandb.py), [compute and seed normalization](https://github.com/allenai/DataDecide/blob/68abc496587935b7211e9894206e78f15d535832/scaling_laws/remote/compile_results.py). The export uses W&B history sampling and a global_step/_step fallback, drops run identity, and stores group and step only. Compute in the upstream evaluation pipeline is estimated as 6*N*tokens, not physical FLOPs. Use log(perplexity) as a corpus-specific NLL only after validating tokenization and provenance; do not average incompatible loss units.

29,665 rows across 1,103 groups, 11 validation perplexities per row; zero duplicate numeric group-step keys, zero missing/nonpositive/nonfinite perplexities, zero invalid steps. Each group maps to exactly one checkpoint path and model-name alias; 825 groups map to multiple W&B project/run identities. 278 groups have one mapped run identity and 5,148 complete loss checkpoints; 229 groups have >=6 loss observations. Multi-ID groups may represent legitimate resumption; not evidence of corruption. Reject pending verified resume lineage. A second calculation from raw inputs reproduced {"rows":29665,"distinctKeys":29665,"bad":0,"uniqueSingleRecordGroups":278,"sixPlus":229,"checkpoints":5148}. The full audit was executed twice in JS with identical serialized output, not as a standalone Node process; standalone wrapper is supplied for reproduction. Input Git blob IDs are connector-reported, not independently hashed.

## Original split support

Intersecting the conservative group-level gate with the old archived corpus-size coverage leaves at most four candidate fitting trajectories (2 C4 at 750M, 2 Dolma1.7 at 530M/750M) and two candidate testing trajectories (DCLM-Baseline at 8M/530M). Exclude 1B short auxiliary seeds 14/15 per upstream code. Only 530M overlaps. These are upper bounds before matching exact seed labels, evaluation steps and chronological cutoffs. They are not verified joins or valid forecast counts. No new evaluation values, fitting or paid compute.

## Reproduce

Download the two pinned raw files and run:

```sh
node scripts/datadecide_loss_provenance.mjs perplexity_metrics_by_group.csv matched_runs_by_s3.json > audit.json
node scripts/datadecide_prior_split_support.mjs
```

Outputs: results/datadecide_loss_provenance.json and results/datadecide_prior_split_support.json.

## Next gate

Reuse the already pinned four HF shards (revision 9919b5a0e61e57a85021263918fa82d6ceaee038, hashes in scripts/datadecide_backtest.py). Acquire only key coordinates and task coverage before opening scores. Verify seed alias mapping against upstream model identities and loss step semantics; no nearest-neighbor loss matching. Candidate MMLU college math target; elementary/high school math and formal logic precursor proxies, not proof of generative mathematical emergence. Freeze a fresh corpus/size holdout using metadata support only; keep original inspected split as a retrospective diagnostic. If a sufficient common panel cannot be established, reject rather than silently relax the join or recycle the holdout. Local DNS prevents direct HF downloads. No new CI execution claimed.
