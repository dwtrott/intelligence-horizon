# Below-threshold entry/re-entry forecast audit — 2026-12-03

Frozen diagnostic: 56876424b1592b6703cddddb15722d49574c76fc. Executed script: 1df64fa9b268f92730ce63a7464924bee19c35bd. Original path-forecast archive SHA256 b41769ddd0175dba2708ead2f04dae1e5542614e5fd86bdc78ca9d41a2f575ab. Both local executions byte-identical; output SHA256 342b582c628abb353a6aa83c6e097b90f822d57f33502b886e1c9af218caaa32. Independent scalar verification checked all 552 probabilities and equal-run log losses (max discrepancy 2.22e-16). All archived continuous forecasts strictly interior. All unsmoothed probabilities lie within dependence-free bounds.

All 56 training origins below .25, zero entry and zero two-above outcomes. In held-out 7B models, 46 of 61 frozen origins below .25, across five runs. Entry (any next two checkpoints >=.25) 16/46, two-above (both >=.25) 6/46. Counts by run (origins/entry/two-above): 16/4/2; 16/6/2; 10/2/1; 1/1/1; 3/3/0. Equal-run event rates .565 and .270; origin-weighted rates .347826 and .130435. No first-ever acquisition claim (re-entry possible). Same original fitted continuous models, no training or tuning for this diagnostic.

| Model | Entry LL | Entry Brier | Entry bias | Two-above LL | Two-above Brier | Two-above bias |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | .53180320 | .16822099 | -.23238304 | .50722953 | .17884477 | -.12633041 |
| Average | .98349000 | .26763260 | -.33526316 | .44443367 | .15047656 | -.18220760 |
| History | 1.42762114 | .45129989 | -.49605263 | 1.22081238 | .26180825 | -.25574561 |
| Static | 1.12622590 | .40671437 | -.44475146 | .76248061 | .23617421 | -.22558480 |
| Velocity | 1.07398122 | .39183236 | -.43078947 | .69708278 | .22651893 | -.21960526 |
| Acceleration | 1.43841810 | .46480815 | -.49654971 | .96572042 | .25179748 | -.25187135 |

Equal-run mean; signed bias p-y. 3125 exhaustive run bootstrap replicates per contrast, descriptive (five runs with very unequal eligible origin counts; one only has one origin). Positive favors additional feature:
- Static -> velocity: entry +.05224468 [.00909495,.08742163]; two-above +.06539783 [.00592209,.16058145]; 4/5 favorable runs each.
- Velocity -> acceleration: entry -.36443687 [-.47786880,-.25197094]; two-above -.26863764 [-.44896022,-.08323766]; 0/5 and 1/5 favorable runs.
- Persistence -> velocity: entry -.54217802 [-1.06355866,-.05110523]; two-above -.18985325 [-.66554465,.12023701].
- Persistence -> average: entry -.45168679 [-1.27411500,.10236102]; two-above +.06279586 [-.11688451,.20135941].

Dependence-free union interval [max(u,v),min(1,u+v)], intersection [max(0,u+v-1),min(u,v)]; widths identical, equal-run means persistence .21763393, average .13733631, history .02217262, static .05187500, velocity .06239583, acceleration .01968750. Narrower intervals do not establish accuracy. Calibration underprediction across all models; smoothing conditional on 56 correlated training residual paths is not a calibrated posterior. Velocity helps nested static model for these exploratory endpoints, still fails persistence for entry. No new holdout or independent family. No actual loss/physical compute controls.

## New external data inventory
GitHub recursive tree query to https://api.github.com/repos/gpoesia/mathcamps/git/trees/main?recursive=1 returned SHA 46593eb08001e0aa084a0a839195ce0a4615a45b, 2903 entries, truncated=false. No Amber or OLMo named blob paths (case insensitive). model-responses/v1 contains 13 JSON files and README, including hf-math, hf-pythia, hf-llemma; no explicitly named Amber/OLMo files. This is filename evidence only, not proof that none of the mixed files contains those models. Ask authors for the underlying longitudinal data or inspect mixed file model IDs without scores; no digitization or new model inference. Kang et al. ICML 2025 https://proceedings.mlr.press/v267/kang25f.html reports pre-memorization train accuracy as predictor of generalization on Llama3 and Gemma2 math tasks. Candidate for future origin-censored signal, not acquired here; retrospective maximum before eventual memorization cannot automatically be used at an earlier origin. Direct container DNS unavailable, connector public tree query succeeded.

## Reproduce
Reconstruct original path forecast as described in results/one_shot_path_forecast_findings.md using original pinned panel and script; then:
```sh
python scripts/one_shot_entry_diagnostic.py one_shot_path_forecast.json one_shot_entry_diagnostic.json
```
Full JSON includes forecast coordinates, probabilities, dependence bounds, calibration bins and contrasts. Full archive accompanies conversation; permanent repo has executable reconstruction and hashes, no new CI run verified. No paid compute.
