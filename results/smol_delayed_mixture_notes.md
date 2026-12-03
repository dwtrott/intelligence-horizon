# Executed delayed-feedback robustness audit (2026-12-02 UTC)

Protocol d7173b4336e885e1a7e7d26431bce445f9411c5a; implementation 6d01658569c5a2c2d0a45648651d63487aa15f49. Fetched Git blob 9e56edb562acd4475fe006199a1593685035dd0b matches locally executed script. Two local standard-library Python executions produced identical bytes (SHA256 6ca2a75f1ee953272056f3028f129ed94674507e41478856a271aa70e9e1443a). Reproduce by extracting smol_attention_results.json and smol_lr_transfer_results.json from the previously verified Actions runs 46817810349 and 46827349511 respectively, then:
```sh
python scripts/smol_delayed_mixture.py /path/to/extracted/archives smol_delayed_mixture.json
sha256sum smol_delayed_mixture.json
```
Both input hashes pinned in script. Full output includes every probability, lane, weight, forecast coordinate, calibration, and contrasts. New execution is local, not independent CI or raw feature replay.

## Mathematical guarantee
For fractional Bernoulli loss l(p,y)=-y log p-(1-y) log(1-p), exp(-l)=p^y(1-p)^(1-y) is concave for 0<=y<=1 (weighted geometric mean). Hence exp(-l(sum w_j p_j,y)) >= sum w_j exp(-l(p_j,y)). Update each lane by normalized exponential losses; the product of normalizers telescopes to sum_j prior_j exp(-L_j). Consequently L_mix <= -log(sum_j prior_j exp(-L_j)) <= L_j-log(prior_j) for every expert in each lane. For a run with m lanes, summing gives cumulative excess over persistence <= m log 2, no independence assumption. This guarantees bounded regret, NOT superiority or calibration. At these sample sizes the bound is loose. Delay is enforced by strict previous end < current origin; results arriving at exactly the origin are excluded conservatively. Archive assumes evaluation results available at end coordinate (actual publication latency unknown).

## Results
Pooled log loss (60 attention and 13 LR forecasts; original fitted experts unchanged):

| Method | Attention | LR |
|---|---:|---:|
| Persistence | .691747233023 | .645212623135 |
| Adaptive history | .692023357897 | .647341429078 |
| Adaptive + static | .692029452439 | .647434572660 |
| Adaptive + velocity | .692035349303 | .647428354970 |
| Adaptive + acceleration | .692039743405 | .647389555025 |
| Fixed full mixture | .692039991374 | .647397127652 |
| Full original expert | .692714649511 | .652826093656 |

Full mixture MSE .000236726054 and .001072311935 vs persistence .000091233072 and .000160713745. Full mixture ECE 1.374424 and 2.641521 percentage points vs persistence .632217 and .781597 pp. Signed bias -1.374424 and +1.064546 pp. Pooled persistence minus adaptive full: -.000292510382, -.002176931890. Exact discrete equal-run bootstrap ranges (descriptive, not confidence intervals): [-.000479286492,-.000106195105] and [-.005532636056,+.000046399589]. Strictly disjoint difference -.000355195477 and -.001291511095. First derivative contribution -.000005896864 and +.000006217690; second -.000004394102 and +.000038799945. These nested mixture contrasts reallocate weights among existing experts and are not isolated coefficient ablations. LR curvature gain concentrated in extreme LR 5e-2; no robust advantage.

Four lanes per run. Only 36/60 attention and 1/13 LR predictions had any matured feedback. Adaptation over the fixed mixture changes pooled loss by just +.000000247969 and +.000007572627. All 292 perturbation checks (flip every not-yet-mature fractional label, hold issued expert predictions fixed) passed; all per-lane regret assertions passed including perturbed histories. This tests mixture causality, not independent verification of upstream features. Persistence wins both datasets and 7 of 9 run-level comparisons. These are retrospective replay results on inspected targets, not fresh holdouts or a deployable winner. No tuning. No new scale or emergence inference.

## New scale and independent math-family inventory
Tan et al., ACL 2026, https://aclanthology.org/2026.acl-long.1444/ ; https://github.com/tanzelin430/The-Scaling-Law-for-Reinforcement-Learning . Publisher describes 63 Qwen2.5 experiments across 0.5B–72B. GitHub recursive tree retrieved at tree SHA 834dbaade2531d68f8acf100f78d4950350bd9aa: 714 entries, truncated=false. It contains benchmark input parquet files and fitted parameter JSON, but no expected analysis/csv/ files, no offline-run output.log files, and no releases returned. The actual analysis README documents Llama base/instruct sources too. Verified config blob 1c708234d6dcd99231731aff5e5a2692408b01bd identifies cumulative_flops, N, step, GSM8K and holdout metrics plus CSV names scaling_law_data_experiment-llama-base.csv, scaling_law_data_experiment-llama-base-run0.csv and scaling_law_data_experiment-llama-instruct.csv. Extractor blob 5379fc7a4c3edffa7d1d93e8de177146fde16396 expects local offline W&B files/output.log. Ignore blob cde166ebbb98151884c4d4fda1a281f38ec9aad7 excludes analysis/data and wandb. No numeric held-out outcomes fetched. A 404 on obsolete analysis/src/config.py was corrected to the actual tree path analysis/src/common/config.py. Do not digitize published plots or substitute fitted law for observations. Actionable request to publisher: raw per-run CSVs with step, N, measured cumulative FLOPs, loss, benchmark counts and protocol; separate Llama and Qwen by family before any outcome access. The publisher's 72B intercept compensation is not an untouched size holdout; fit it only on designated origin-available history if testing their law. Another possible Llama candidate https://huggingface.co/JaeWooShin/Llama-3.2-1B-few-gt-N64-u1-lam5-guided documents item-level final checkpoint scores but repeated checkpoint coverage not verified; tree web access failed. No paid compute.
