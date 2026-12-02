# OLMo RL logging source trace (2026-12-02)

Inspected public allenai/open-instruct default-branch file contents using GitHub, retaining blob IDs. These are current source observations, NOT the exact source versions used for the historical runs.

| File | Git blob | Finding |
|---|---|---|
| [open_instruct/grpo_fast.py](https://github.com/allenai/open-instruct/blob/main/open_instruct/grpo_fast.py#L1613-L1683) | d1af0b8c75841307ea72ca291f76a7d7fa7246fb | training metrics include episode, global_step, training_step; wandb.log explicitly passes training_step as step. Checkpoint directory includes step_<training_step>; eval launcher gets training_step and model location. |
| [open_instruct/utils.py](https://github.com/allenai/open-instruct/blob/main/open_instruct/utils.py) | 0e7bb626a84ac9ef5a27af63f0885ff83a1803bb | launch_ai2_evals_on_weka passes --step training_step and wandb_run_path to submit_eval_jobs_old.py |
| [scripts/submit_eval_jobs_old.py](https://github.com/allenai/open-instruct/blob/main/scripts/submit_eval_jobs_old.py#L670-L692) | 411466465ff8a25134e801775e53bf9117663fdc | passes step to scripts/eval/oe-eval.sh |
| [scripts/eval/oe-eval.sh](https://github.com/allenai/open-instruct/blob/main/scripts/eval/oe-eval.sh#L135-L155) | ac39939cb91917ee84318bf7ebf376aa432a6dd3 | explicit step in datalake args and --wandb-run-step passed to oe-eval-internal launcher when W&B configured |

This is more specific than the earlier generic asynchronous logging hypothesis: an explicit evaluated-model step is passed through the launcher in the current code, but the implementation that persists evaluation results is downstream in oe-eval-internal. Need to determine whether the historical runs used the same path and whether that step survives in public history under a separate field. Current source cannot prove either. If separate score events share checkpoint identity but not W&B _step, recover that identity and the time when results became available before constructing any forecasts. If no such mapping is accessible, retain gate failure. Do not assume current training_step equals eval event _step or use nearest step. No benchmark values retrieved, no additional forecasting or inference, no CI run claimed.
