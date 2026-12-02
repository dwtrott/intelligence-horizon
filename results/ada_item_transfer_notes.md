# Matched-item transfer: executed exploratory results

Protocol da922a403895bead9a5ef18a851710e7438793e7; script d03c368716fb5209ccb93d8fe607c425a90824ff, Git blob 24ba496192e322867ef49f5384904c64482eb6d8 matches locally executed script. Python NumPy 2.3.5/SciPy 1.17.0, OPENBLAS_NUM_THREADS=1, two successful byte-identical runs. Script SHA256 34c964235130aa108c5df3872e8af1a9f1a2bee7faba0e9d4d607623efbb20f1; full numerical JSON SHA256 f839242832bf88285ac8f3dbab5da35d1d0ce027e49291fea694445f2dec83e1. Reproduce with OPENBLAS_NUM_THREADS=1 python scripts/ada_item_transfer.py ARCHIVE_DIR output.json; artifact IDs and SHA256s are in script, source training run 46789745043 and heldout run 46790043751. All 5 ZIP hashes and matched 947 item identities verified. Initial execution failed on split-label assertion (publisher archive uses 'test', not 'heldout'); corrected before fitting. Max gradient residual 2.74e-9. 8100 training item-origins, 10800 test item-origins (4586 weak), same original 12/16 aggregate origins. No test fitting. Source training reference uses two other configurations, test reference uses three; possible feature noise shift. All derivatives use five observed points, actual coordinates per 100 steps, no outcome-side values. Fixed ridge .1. No noise deconvolution for individual derivatives; smoothing and ridge only. This is a new item-specific predictor, not the previous aggregate-logit shift model.

| model | test item LL | weak item LL | aggregate LL | item ECE | item bias |
|---|---:|---:|---:|---:|---:|
| persistence | .274117276 | .074086733 | .650160796 | .004942041 | .001292156 |
| base | .274151363 | .074158514 | .650151804 | .006475733 | .006197790 |
| own dynamics | .273082106 | .073925030 | .650182186 | .006588064 | .006464530 |
| static Minerva | .273096474 | .073922580 | .650186787 | .006585486 | .006442600 |
| Minerva velocity | .273081691 | .073918395 | .650182090 | .006562286 | .006373448 |
| Minerva curvature | .273070516 | .073909051 | .650178558 | .006444549 | .006234159 |
| source static endpoints | .273040861 | .073734523 | .650165584 | .006559864 | .005985137 |
| source velocity | .273036231 | .073706594 | .650163344 | .006505480 | .005928985 |
| source curvature | .273027495 | .073681775 | .650161856 | .006435367 | .005882566 |

Aggregate forecasts here average smoothed item probabilities; persistence aggregate LL differs from previous raw-mean persistence. The full model improves weak item LL vs persistence by .000404959 and vs Minerva curvature by .000227276; static endpoints explain most of the latter (about 77%). Weak-item bias .004611787 vs .005289091 persistence; aggregate and pooled item calibration do not improve over persistence. Full item LL improvement vs persistence is .001089781, mostly attributable to own item dynamics. No improvement in aggregate LL over persistence; the original raw-mean aggregate persistence also beats every model in this table.

Paired incremental item log loss reductions, 1e-6 (positive better):
| group | Minerva velocity | Minerva curvature | source velocity | source curvature | persistence - full |
|---|---:|---:|---:|---:|---:|
| all | 14.7825 | 11.1758 | 4.6297 | 8.7358 | 1089.7807 |
| all GRPO n32 | 29.3194 | 22.2868 | -15.7508 | -11.8955 | 561.0294 |
| all Ada normstdtrue | .2455 | .0648 | 25.0102 | 29.3671 | 1618.5321 |
| all strict disjoint | 55.9232 | 41.0423 | 19.7919 | -15.0833 | 226.4143 |
| weak | 4.1850 | 9.3440 | 27.9290 | 24.8193 | 404.9586 |
| weak GRPO n32 | 6.3893 | 15.2907 | 32.7950 | 23.4406 | 441.1038 |
| weak Ada normstdtrue | 2.1454 | 3.8417 | 23.4267 | 26.0950 | 371.5145 |
| weak strict disjoint | 6.8570 | 5.6043 | 28.0050 | 20.1483 | 351.7698 |

Remove each adjacent pair of origins in both runs, weak subset LL reduction range: Minerva velocity [3.3111,5.1136]e-6; Minerva curvature [7.5825,11.5797]e-6; source velocity [24.5869,29.5691]e-6; source curvature [22.2842,27.7409]e-6; persistence - full [372.3831,433.1639]e-6. These are descriptive sensitivity ranges, not confidence intervals. Previously weak items have zero observed sustained transitions by earlier gate, so this is a conditional correctness forecast, not an emergence-event prediction.

## Independent-family acquisition lead

Official Olmo 3 posttraining run inventory (https://github.com/allenai/open-instruct/blob/main/scripts/train/olmo3/README.md) explicitly identifies RL run paths under ai2-llm/open_instruct_internal: 7B Think buq6ny46, 32B Think 29h723j6, 7B RL Zero Math w0ql4f5r, 7B Instruct p0l9m3ri, 32B Instruct 9gzo45lx. Also 7B Think no-pipeline pvb181bq. This is stronger metadata evidence than a pretraining monitoring link and could support within-family scale comparisons. Three direct run page requests (Think 7B, 32B and RL Zero Math) redirect to forge.coreweave.com and cannot be read here. No metric contents or cadence verified; no new family outcomes inspected. Next gate: obtain public W&B API history-key inventory and evaluation coordinate counts without exposing values; verify evaluator/version, prompt format, sample count, training continuity and loss/compute definitions. Do not assume public access or same protocols from run IDs. The October 4 2026 paper https://arxiv.org/abs/2610.04978 motivates reference-run gains but public raw data availability not established; both bases are Qwen lineage. No paid compute, no independent CI reproduction yet.

Limitations: post-hoc use of already inspected outcomes, shared benchmark item identities, related RL runs only, small number of independent trajectories, unresolved raw grading discrepancy, unverified sampling assumptions, no general loss or FLOPs, same training coordinate not same compute across configs. No claims of novel math reasoning, scale law or prospective validation. A fresh family and item holdout is needed.
