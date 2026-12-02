# OLMo logging lattice and Ada raw/published disagreement (2026-12-02)

This is a retrospective provenance audit, not another fit. Downloaded two original GitHub Actions artifacts and verified their ZIP SHA256 against runner logs: OLMo run 46959725371 artifact 15647627317, and Ada failed gate run 46951772121 artifact 15645125862. Both local CPU executions of scripts/reasoning_artifact_audit.py produced byte-identical JSON (SHA256 d31b61fdb96602645c6c0dd094cddbae594c68300739fe05f11049a2fcd4a8ae). Script blob a9f01c73c6fcb8ce2e5c1ccbcf373cf333cec6d4 matches local. Reproduce with the two ZIPs in one directory (names and checksums in script):
`python scripts/reasoning_artifact_audit.py DIRECTORY OUTPUT.json`.

## OLMo
All observed training-control logging coordinates share gcd 256 in all three runs; all 84 benchmark events are off that lattice (20 + 22 + 42). Dividing by 256 and flooring is used ONLY as a diagnostic, NOT an evaluated-checkpoint mapping. Counts:
| run | AIME24 buckets/events | AIME25 buckets/events | MATH500 buckets/events | common buckets | common unique buckets |
|---|---|---|---|---|---|
| kl07u3lf | 5/5 | 7/8 | 7/7 | 0 | 0 |
| ydkgbnai | 2/6 | 2/8 | 2/8 | 1 | 0 |
| zim8gcyv | 10/21 | 10/21 | absent | 2 | 1 |

In ydkgbnai common bucket 2001 has three records per metric, all after the last sampled training-control coordinate. In zim8gcyv terminal bucket 2000 has 12 events per AIME year. Therefore even coarsening the logged step by the observed lattice cannot yield a usable panel; one cannot infer which evaluations belong to which training checkpoint or average the terminal events. Sampled coverage is not exhaustive. No benchmark scores acquired or fitted. This supports the asynchronous logging concern and motivates explicit checkpoint metadata rather than nearest-neighbor joins.

## Ada
The failed gate is now explained: all 272 problem+reference hashes match across early checkpoints, but raw pass@1 and pass@2 do not reproduce publisher aggregate scores. Independent histogram arithmetic:
| step | raw successes / 17408 | published implied successes | raw ordered success pairs | published implied ordered pairs |
|---|---:|---:|---:|---:|
|250|3913|4657|148994|191206|
|300|3981|4727|154396|199198|

If response identities and denominators are identical, at least 744 and 746 binary grades, respectively (4.274%, 4.285%), must disagree: each changed label can change total successes by at most one. The pass@2 moment constraint yields a weaker lower bound because one label can change ordered success pairs by at most 126. This does not establish that the underlying response identities match or which grades are correct; differences in generations remain possible. Raw and published changes in pass@1 are +0.390625 and +0.402114 percentage points, respectively, but similar aggregate movement does not validate item-wise velocity/curvature. Keep tracks separate. No held-out acquisition from this source.

## Next acquisition
New score-blind script 79f956e1e4e1002b1b159011fb4de51992730213 and workflow e0a69dccc1aa0817db3501a917efd8dd91350c86 inventory the official One-Shot RLVR public project https://wandb.ai/yipingwanguw/verl_few_shot and OLMo explicit checkpoint/timestamp field co-occurrence, using bounded anonymous CPU metadata requests. Prior notes already identified the paper; this is a new acquisition attempt, not a new source discovery. The README https://github.com/ypwang61/One-Shot-RLVR explicitly documents W&B data for three Qwen-lineage bases (1.5B, 7B, R1-distilled 1.5B), but not for the Llama experiment. No independent-family claim. Co-occurrence of a training step or timestamp is not sufficient proof of evaluation identity/availability. No scores persisted. Workflow execution not yet verified at time of writing; local DNS prevents direct access. Keep the previous frozen forecasting splits untouched; new cohort splits must be frozen before score access. No paid compute requested. Existing PR workflows may be retriggered by commits; no new model training or inference.
