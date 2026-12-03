# Olmo stage-1 alignment audit (2026-12-01 UTC)

Source: official [OLMo-core revision f11e3608ffd637c3bfcadda3fda96d5db4fe4867](https://github.com/allenai/OLMo-core/tree/f11e3608ffd637c3bfcadda3fda96d5db4fe4867/src/scripts/official/OLMo3). Inspected published checkpoint CSVs and scripts; no held-out outcome scores inspected.

| Model | Stage-1 checkpoint rows | Tokens per step | Last step | Last tokens | Rows inconsistent with step × batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7B | 1415 | 4194304 | 1413814 | 5929965715456 | 0 |
| 32B | 680 | 8388608 | 679000 | 5695864832000 | 0 |

Reproduction: filter each official CSV to Stage == stage1_pretraining, parse Step and Tokens Seen as integers, count rows where Tokens Seen != Step * global batch size. The 7B stage-1 continuation script loads step596047, while retaining the same batch size. The 32B CSV directory name stego32-highlr-filter3 agrees with the candidate monitoring run name prefix. These establish the public checkpoint coordinate, not automatically the W&B logging coordinate. Require exact documented checkpoint or validated offset from logged global step/token metadata before joining. No nearest-future join; no mixing stage 2/3. The 32B endpoint token total differs from the rounded README training total; use exact CSV coordinates and flag the discrepancy rather than substituting the prose total.

Coverage audit in scripts/olmo_sampled_coverage.py selects three long stage-1 segments from metadata only: 7B ej79z38y, 32B 9o6ojvac and 0ttgnsmq. It queries each exact key independently, checks duplicate conflicts, records step-set intersections and hashes at two sample budgets, and does not persist scores. Sampled coverage does not establish exhaustive history. Do not combine or count the two 32B runs as independent trajectories. Freeze the final horizon and splits using only coverage and checkpoint coordinates after this audit; no predictive fit yet. ARC is a general reasoning proxy; math BPB is not solve rate.

No GPU or paid compute used.
