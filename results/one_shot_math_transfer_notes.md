# One-Shot RLVR mathematical transfer (2026-12-02)

Frozen script commit [f8612e0](https://github.com/dwtrott/intelligence-horizon/commit/f8612e0a85ce74ceea0432fb023a0f35d5212614) precedes score retrieval. Public standard CPU workflow [46991730208](https://github.com/dwtrott/intelligence-horizon/actions/runs/46991730208), job 143860232355: acquisition, two fits, byte comparison and artifact upload all succeeded. [Full artifact 15664643087](https://github.com/dwtrott/intelligence-horizon/actions/runs/46991730208/artifacts/15664643087), ZIP SHA256 2d6459ad9048727483072fed3979c94009459d584c563ad4e94802e13cc4d35f; downloaded ZIP digest matches server metadata. Both JSON digests independently match runner logs: panel 8a9f7652b2925a5048e8b090ea587fff317d580007d05d8e5c68784afc7c14e0, results 4c94ddb6b0162a7c82b10f37d12efbbcf0b21ace793da85f0e3c55c7069cb3a9. All 717 matched scores acquired at both budgets with exact agreement. Independent local audit reconstructed forecast targets and anchors from panel and recomputed every model/cohort log loss, Brier, calibration bias to within 1e-12. All 40 fits checked by two optimizers, maximum prediction difference 4.4563e-8. Exact score fractions verified for all 717 pairs; permanent panel archive script d7c9cca7f6abbc694dc36865715c08db8927339f with checksum assertion; locally generated encoding decodes byte-identically and fetched committed encoding has matching FNV-1a 65263939. Remote archive script itself not yet executed. Artifact includes all predictions.

## Design
All 13 zero-start records, no stitching. Fixed 20-step cadence, five past observations, 40-step horizon, training destinations <=240 and test origins >=240. Primary 56 training examples across eight 1.5B records, test 124 forecasts across five 7B records. Secondary base-only training (28 examples) uses same test. Additional leave-one-small-run-out temporal validation 411 forecasts across eight records. Same rows for every model, equal run weights, fixed ridge and no outcome tuning. Five-point target average anchor and target history include target velocity and curvature; static precursor adds latest and average MATH500; then adds MATH500 first and second derivatives from past-only local quadratic. No validation loss or physical compute: log training step is proxy only. Historical availability and lineage not fully verified.

## Held-out fractional Bernoulli log loss (lower better)
| Model | pooled 1.5B -> 7B | base-only 1.5B -> 7B | small leave-run-out |
|---|---:|---:|---:|
| persistence | .538264620 | .538264620 | .397393099 |
| five-point average | .538621225 | .538621225 | .396210384 |
| target history + step | .541842112 | .539241797 | .397256608 |
| static | .541713128 | .539070633 | .397242698 |
| velocity | .541401533 | .539049554 | .397212377 |
| acceleration | .542236576 | .538925732 | .397306889 |

Primary incremental velocity +.000311595, descriptive 95% run bootstrap [.000174350,.000428515], benefits five of five 7B records. Acceleration -.000835043 [-.001078720,-.000535770], harms all five. Full model vs persistence -.003971956 [-.007698418,-.000843155]. Base-only velocity +.000021079 [-.000068593,.000105807], acceleration +.000123822 [-.000543737,.001106424]; neither survives uncertainty. Small leave-run-out velocity +.000030321 [-.000154462,.000222454], acceleration -.000094512 [-.000194028,.000004166], full vs historical average -.001096504 [-.002039707,-.000290141]. 5 runs share ancestry and may not be independent, intervals descriptive only.

Primary Brier and signed calibration bias (prediction minus observation): persistence .176842574 / -.7082 pp, five-point average .177055511 / -1.7796 pp, velocity .178006482 / -3.5192 pp, acceleration .178278482 / -3.8377 pp. Base-only acceleration .177145942 / -.6368 pp, run absolute mean bias 2.0295 pp vs persistence .7785 pp. Pooled full model's degradation is predominantly run bias: equal-run MSE decomposition, squared run bias .00175097 and within-run variance .00126655 versus persistence .00009027 and .00149135. Secondary base-only training substantially reduces this bias but does not beat persistence. Descriptive group-level mean observed AIME at early training destinations (steps 120..240): base1.5B .124107, distill1.5B .148512, base7B .193095; later destinations (>=280): .142746, .135143, .231437. This is distribution shift, not evidence of a causal scale law. Base1.5B and distill1.5B leave-run-out historical averaging both win (.406241060 and .386179709). No evidence for robust derivative advantage over strong baselines.

## Reproduce offline
From repo root, install numpy==2.2.6 scipy==1.15.3, then:
```
python scripts/one_shot_panel_archive.py
OPENBLAS_NUM_THREADS=1 python scripts/one_shot_math_transfer.py fit one_shot_panel.json one_shot_results.json
```
Exact output checksum may depend on numerical library build; archive exact input and workflow output above.

## Limits / next gates
Source [One-Shot RLVR](https://github.com/ypwang61/One-Shot-RLVR#wb) explicitly describes public W&B histories for three Qwen-derived models, not Llama, despite Llama experiments in paper. Published external eval differs from training validation framework; do not pool or infer scoring protocol from final reported tables. Numerically all AIME scores lie on 1/240 and MATH500 on 1/500 grids; this alone does not establish sample independence or identical protocols. Format sensitivity is a known issue in source study. Need actual run configuration/revision, validation generation protocol, checkpoint availability and full loss/compute controls, plus genuinely independent architecture. AIME accuracy is proxy, not format-neutral emergence. No independent-family or physical-compute/validation-loss-controlled claim. No paid compute. Next milestone: verify metadata and find independent longitudinal model with matching benchmark and loss/compute support; preserve these frozen results, no tuning on 7B holdout.
