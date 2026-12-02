# Successful coordinate recovery and One-Shot RLVR inventory (2026-12-02)

The previously committed bounded probe succeeded: Actions run [46982785476](https://github.com/dwtrott/intelligence-horizon/actions/runs/46982785476), job 143828208043; [artifact 15661306384](https://github.com/dwtrott/intelligence-horizon/actions/runs/46982785476/artifacts/15661306384). Downloaded ZIP independently and verified SHA256 f265ca9ab117192bc8da905ee5545df3a07064d6de75f6a5623410671064ead0 against runner log. Eight OLMo records and 21 One-Shot records accessible. No benchmark values retained.

## OLMo explicit step recovery
All 40 metric/coordinate query pairs returned stable samples across budgets 500 and 3000. Each of the 84 benchmark log records carries a plain `step` field (as well as a timestamp), but none co-occurs with training_step, global_step or episode. Plain step values are multiples of 100, not the log event index, and sometimes decrease in logging order. This is a strong candidate for evaluated-checkpoint identity, not yet an independently verified historical source mapping. Common unique candidate step sets:
- kl07u3lf (AIME24, AIME25, MATH500): 500, 800.
- ydkgbnai (same three): 1600.
- zim8gcyv (AIME24 and AIME25 only): 100, 200, ..., 1900; both have two records at 2000, excluded without inspecting values.

There are 10, 9, and 19 pairwise inversions of the candidate step values within the individual benchmark logging sequences of these three runs, respectively. A causal check on the DAPO record: first AIME evaluations are candidate step 500, logged at indices 293633/293634 (floor(index/256)=1147). Thus treating scores as available at their evaluated step is not justified. The logging bucket minus candidate step ranges 39–687, 101–1255, and 0–1600 respectively. These are logging-coordinate differences, NOT verified elapsed training steps or wall-clock delays. No MATH500 for DAPO, and neither MATH500 panel passes the original common-coordinate threshold. Need historical logger version/metric semantics and training-row timestamps to verify availability, and to establish whether duplicate evaluations at step 2000 have identical protocol. Do not stitch restarts. No OLMo fit.

## One-Shot RLVR
The public inventory of https://wandb.ai/yipingwanguw/verl_few_shot contains 20 records exposing both `val/test_score/simplerl/aime24` and `val/test_score/simplerl/math500`: eight nominal Qwen2.5-Math-1.5B, eight nominal Qwen2.5-Math-7B, four nominal DeepSeek-R1-Distill-Qwen-1.5B. One extra record has MATH500 only. All 20 dual-metric records also expose `actor/loss` and sequence-length fields. This is promising for scale and training-recipe comparisons; policy loss is not general validation loss and sequence length is not physical compute. Repeated display names and shared lineages preclude treating these as independent trials. Current source trainer [verl/trainer/ppo/ray_trainer.py](https://github.com/ypwang61/One-Shot-RLVR/blob/main/verl/trainer/ppo/ray_trainer.py) blob cf6b7afb499c07296b9bc702e131259bfea659d8 synchronously calls _validate and logs with self.global_steps (lines 1019–1021, 1148–1166), retaining per-source validation accuracy by step (748–753). Historical source revision, run lineage and metric definition remain to be validated.

New coordinate-only screen frozen in bc503d1a94776d7847928ae0f0b06d6da5ec2ab2, requiring at least 12 common AIME/MATH coordinates and stable samples; run IDs explicitly enumerated. Not a frozen forecasting split; freeze that after coverage and protocol verification but before scores. No new forecast scores or event fit yet.

Reproduce candidate coordinate sets from authenticated ZIP:
```python
import collections, json, zipfile
with zipfile.ZipFile('reasoning-coordinate-probe.zip') as z:
    d=json.loads(z.read('reasoning_coordinate_probe.json'))
for run in ['kl07u3lf','ydkgbnai','zim8gcyv']:
    a=[r for r in d['audits'] if r['run']==run and r['key']=='step']
    assert all(r['stable'] for r in a)
    s=[collections.Counter(v for _,v in r['3000']['pairs']) for r in a]
    common=set.intersection(*(set(v) for v in s))
    print(run, sorted(v for v in common if all(c[v]==1 for c in s)))
```

All this is source/coordinate feasibility, not independent-family validation, no new inference, no paid compute. The original splits remain unchanged.
