# Executed One-Shot RLVR coordinate screen (2026-12-02)

Workflow [46983488265](https://github.com/dwtrott/intelligence-horizon/actions/runs/46983488265), job 143830744883, completed successfully. [Artifact 15659753292](https://github.com/dwtrott/intelligence-horizon/actions/runs/46983488265/artifacts/15659753292) downloaded and ZIP SHA256 561aadf2bf8642283d3875db7383b470c4e8b75b3c497453bbfccdb110269dbb independently matched runner log. The score-blind screen was fixed at bc503d1a94776d7847928ae0f0b06d6da5ec2ab2 before acquisition.

| Nominal group | Records passing | Matched evaluation coordinates | Start-at-zero records | Start-at-zero coordinates |
|---|---:|---:|---:|---:|
| Qwen2.5-Math 1.5B | 8/8 | 485 | 4 | 281 |
| Qwen2.5-Math 7B | 8/8 | 306 | 5 | 194 |
| R1-Distill-Qwen 1.5B | 4/4 | 242 | 4 | 242 |
| Total | 20/20 | 1033 | 13 | 717 |

All twenty have >=12 exactly shared AIME24/MATH500 logged coordinates and stable benchmark-coordinate samples at both budgets. The seven nonzero-start records may be continuations; repeated names and touching endpoints require lineage checks, no stitching. One run has unstable sampled sequence-length and timestamp coordinate sets (7255901031...). Only three records have any complete same-step actor/loss, sequence-length and timestamp control overlap: 73 (distill 4-shot, starts 0), 77 (7B 4-shot, starts 0), 21 (1.5B pi13, starts 2000). All other 17 have zero finite actor/loss records returned at higher budget despite schema keys. This may reflect unavailable values or history endpoint behavior; not proof loss was never logged. Actor loss is policy training loss, not independent validation CE. Sequence-length maximum is not a cumulative token count. No score values retained, no model fit or new held-out metric.

Next gate: inspect historical configuration/commit and restart lineage, confirm validation protocol (same benchmark split and sampling policy), audit actor/pg_loss and actor/kl_loss coverage without scores, distinguish actual evaluated step from event time. For a separate fresh partial-control pilot, retain only the 13 zero-start records, hold out the 7B group entirely and use a fixed chronological cutoff/horizon defined before outcome access; use target history, persistence and five-point trailing average, training step proxy, static MATH500 and one-sided velocity/curvature; do not call it a physical-compute or validation-loss-controlled result. Do not use nonzero-start records or change split based on scores. Full-control comparison only on validated common support; if not sufficient, report gate failure. No genuine emergence or independent architecture validation claimed.

Reproduce screen summary from authenticated ZIP:
```python
import collections,json,zipfile
with zipfile.ZipFile('one-shot-coordinate-gate.zip') as z:
    d=json.loads(z.read('one_shot_coordinate_gate.json'))
a=collections.defaultdict(lambda:[0,0,0,0,0])
for r in d['runs']:
    assert r['screen_pass']
    c=r['common_eval_steps']
    g=a[r['nominal_group']]
    g[0]+=1; g[1]+=len(c)
    g[2]+=min(c)==0; g[3]+=len(c) if min(c)==0 else 0
    g[4]+=bool(r['intersection'])
print(dict(a))
```

No paid compute requested. This is a materially improved mathematical coverage resource compared with the OLMo logging histories, but it remains Qwen-lineage and not an independent-family result.
