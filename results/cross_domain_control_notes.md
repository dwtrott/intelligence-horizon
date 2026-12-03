# Paired cross-domain precursor specificity — 2026-12-02
Protocol frozen before this contrast: 4be4482990c33435a62bbafb5fdcd4a5c963fcb7. The original ARC precursor is the mean of ARC-Easy, PIQA and OpenBookQA (normalized accuracy, shot settings as in the original workflow); the college math precursor is the mean of elementary and high-school MMLU mathematics. Swap only precursor level and derivatives; all target history and other covariates unchanged. 227/255 coordinate pairs matched exactly in each direction; no new raw outcomes. Both size and corpus excluded, temporal gap checked. 336 fits; BFGS and trust-exact independent optimization discrepancy max 5.627326221668838e-8; max gradient 5.208244290027695e-7; repeated local executions byte-identical. Committed script blob 9b67536618bcf250fbc0d206f5f1b95e1a0c9ead fetched back and matches executed Git blob. Complete result SHA256 9f557934dfbfd9129af9c37374e409b0e343323e17ecf36bbf14c2b7c3134431 (full JSON delivered separately with this report). No new CI claimed.

## Pooled log loss (equal-run weighting)
| Model | ARC | College math |
|---|---:|---:|
| Persistence | .629071522 | .584944566 |
| Target history | .629386584 | .584178640 |
| Own static | .629397114 | .584100516 |
| Own velocity | .629314061 | .584480948 |
| Own acceleration | .629220943 | .584456871 |
| Cross static | .629379937 | .583968455 |
| Cross velocity | .629360400 | .583759608 |
| Cross acceleration | .629358304 | .583299274 |

Math cross acceleration improves over own acceleration by .001157597, descriptive size bootstrap [.000841468,.001473727], corpus [.000358534,.002073271]. Cross velocity improves over cross static by .000208847, size [.00003185,.00033130], corpus [.00002839,.00040900]; cross acceleration adds .000460334, size [.00030610,.00069896], corpus [.00024001,.00069275]. Math cross acceleration beats persistence by .001645292, size [.000552798,.002420751], corpus [.000738768,.002582801], but loses to existing five-checkpoint historical average (.582507386) and loss-only (.583276277). Cross acceleration ECE10 .016785148 vs own .025953904 and persistence .021565236; squared error .001646391 vs own .002070547 and persistence .002293927. ARC own acceleration beats cross acceleration by .000137361, both descriptive ranges include zero pooled; constant-LR .000147563, size [.000033846,.000269053], corpus [.000052909,.000281609]. Pooled ARC persistence wins; ECE10 .008662421 vs own .012214362 and cross .012293385.

## Phase and scale
| Target / group | n | Own acceleration | Cross acceleration | Persistence |
|---|---:|---:|---:|---:|
| ARC constant | 89 | .622539212 | .622686775 | .622598990 |
| ARC cooldown | 166 | .632849198 | .632981600 | .632586039 |
| Math constant | 89 | .585737202 | .584834722 | .586844967 |
| Math cooldown | 166 | .583281050 | .582035528 | .583533611 |
| ARC 130M | 64 | .576732026 | .576822933 | .576652952 |
| ARC 400M | 62 | .617684752 | .618118466 | .617599230 |
| ARC 1.3B | 63 | .657748167 | .657882988 | .657637150 |
| ARC 1.7B | 66 | .664718828 | .664608830 | .664396755 |
| Math 130M | 64 | .565170750 | .563847846 | .565604197 |
| Math 400M | 62 | .581713900 | .580089350 | .582350597 |
| Math 1.3B | 63 | .590377228 | .589504593 | .592084848 |
| Math 1.7B | 66 | .600565608 | .599755306 | .599738621 |

Cross-domain dynamics beat own mathematical dynamics across all scales; no monotonic improvement, and largest scale loses narrowly to persistence. This suggests that apparent prerequisite specificity is not established; general reasoning features could be less noisy or represent shared training progress. It does not demonstrate causal dependencies. Cross features are NOT a true null control. These are inspected outcomes, near-chance math, single architecture family, shared items, only four size/six corpus clusters. Bootstrap descriptive; no population confidence intervals. Raw feature extraction not independently redone. LAMBADA and 6NT proxies only.

## Reproduction
Download JSON from ARC artifact https://github.com/dwtrott/intelligence-horizon/actions/runs/46854519921/artifacts/15590697350 and math artifact https://github.com/dwtrott/intelligence-horizon/actions/runs/46859199088/artifacts/15592947595; extract files and run OPENBLAS_NUM_THREADS=1 python scripts/cross_domain_control.py ARC.json MATH.json result.json. Input SHA256 pinned in script. Output has every individual forecast, fit, group metric, uncertainty contrast. Local NumPy/SciPy only.

## Fresh advanced math acquisition
New candidate: AdaptThink report (https://bojieli.github.io/ai-agent-book/chapter8/AdaptThink/TRAINING_REPORT/), public W&B run https://wandb.ai/bojieli-pine-ai/adapt_think_verl/runs/wubbn5tj, 42 reported validation rows every 10 steps (0–410), DeepSeek-R1-Distill-Qwen-1.5B; GSM8K, MATH500 single sampled responses and AIME2024 mean@16; run crashed after step 410, boxed grader and changing reasoning-length distribution, no per-example retained outputs. Baseline run duplicates step 0. Raw W&B history not acquired: web run inaccessible and local DNS fails. Need exact history export, metric keys, schedule, stepwise loss/time/compute metadata before freeze; not independent scale replication. Open-Reasoner-Zero (https://github.com/Open-Reasoner-Zero/Open-Reasoner-Zero) describes repeated AIME2024/MATH500 benchmark scores averaged over 16 samples for 7B/32B, but no W&B link found on README and figures are not raw measurements. No paid compute. No new emergence events or genuinely fresh held-out results.
