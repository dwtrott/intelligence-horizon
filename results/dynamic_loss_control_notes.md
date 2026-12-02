# Dynamic loss control: results (2026-12-02)

Frozen protocol 099cdca63c82d0ca737637f8a6624e77fb3b0860, script commit 698ee248423fac9cece204e0108498d3d4e1def5. Run:
`OPENBLAS_NUM_THREADS=1 python scripts/dynamic_loss_control.py open_sci_v02_forecast.json open_sci_v02_math_forecast.json dynamic_loss_control.json`
Two actual local executions produced byte-identical results, SHA256 19e8be1336d9c51c25ddea390b14496da4a7c414ba5c6729c919b98130086377. Exact script Git blob 180651dee3d22335cffd72e0a179bac2e0e7b1ef verified against fetched repository content. Full predictions and coefficients are in the generated JSON attached to the research report (not committed here). Input archives are pinned by SHA256 in script. 192 fits checked independently using BFGS/trust-exact; max prediction discrepancy 2.7771126953624048e-08, max gradient 1.8301458462599562e-07. Least-squares/pseudoinverse loss derivative discrepancy 6.00908212078366e-15; checkpoint geometry matches archived matrices.

118 training origins, 156 test origins (all cooldown), 24 size/corpus folds. Train outcomes strictly precede earliest test history. Each fold simultaneously excludes held-out size and corpus. Same 24B token-scaled derivative coordinate and ridge penalty as prior archived analysis.

| Model | Run-macro log loss | ECE10 | Brier |
|---|---:|---:|---:|
| Mean5 | .582474477 | .004232143 | .196759391 |
| Persistence | .584983244 | .023148810 | .197751091 |
| History | .589384903 | .044549339 | .199108793 |
| Static | .589702067 | .045595730 | .199204197 |
| Velocity | .588539736 | .041235632 | .198805380 |
| Acceleration | .588483665 | .040806284 | .198788388 |
| Loss dynamics + history | .590401353 | .047906864 | .199434664 |
| Loss dynamics + static | .590945571 | .049160768 | .199592758 |
| Loss dynamics + velocity | .589749406 | .045198607 | .199183017 |
| Loss dynamics + acceleration | .589703981 | .045038227 | .199170399 |

Incremental velocity conditional on loss dynamics +.001196165 (size descriptive 95% [.000459123,.002054941], corpus [.000350850,.002483736]). Acceleration +.000045424 (size [-.000438081,.000449687], corpus [-.000212571,.000317107]). Full precursor model over dynamic loss + history +.000697371 (size [-.000280127,.001674869]). Adding loss dynamics to full precursor model worsens pooled log loss by .001220317 (size improvement interval [-.002239061,-.000543301]). Historical mean beats full dynamic model by .007229505 (size interval for mean5 minus full [-.014626765,-.003210030]). All intervals descriptive with few clusters. Mean5 squared score error .001256098 versus full .003667105.

| Size | Mean5 | Acceleration | Loss dynamics + acceleration |
|---|---:|---:|---:|
| 130M | .567601506 | .583230124 | .586018019 |
| 400M | .578047889 | .580203657 | .581210428 |
| 1.3B | .587296833 | .590060312 | .590554354 |
| 1.7B | .596951679 | .600440566 | .601033125 |

Velocity survives incremental conditioning, but no full model beats mean5; loss dynamics worsen all four scales. The complete-case gate removes all constant-LR test origins, and reduces training support; cannot attribute larger errors solely to adding loss features across the original cohort. Within this matched subset the loss-feature comparison is controlled. All results retrospective, no new independent family, no causal claim, no population CI, no raw pipeline reconstruction. LAMBADA is a task-specific loss proxy. No paid compute.

## Acquisition screen

- https://github.com/trillion-labs/rBridge and https://huggingface.co/datasets/trillionlabs/rBridge provide reasoning trace / token confidence resources, not a verified released longitudinal panel of model-specific weighted NLL and held-out accuracy. Published approach offers an alternative continuous capability measurement; repository documents mask mode, paper token-probability mode marked coming soon. Do not equate trace-generator logprobs to proxy-model NLL. Need released checkpoint scores before backtest; no new inference authorized.
- https://huggingface.co/datasets/parksoojae/math-recursive-eval-traces explicitly fixes both models to training step 100 despite repeated inference trajectories; useful for measurement audit, not training-time derivatives. Dataset has separate answer_correct and format_valid fields, potential paired format audit without new inference.
- Reconciled prior OLMo 3 acquisition notes: earlier anonymous exact-ID probe already failed all ten lookups (results/olmo_rl_metadata_notes.md). Next action is enumerate public report projects (rather than re-querying same IDs), without saving scores. Official source https://github.com/allenai/open-instruct/blob/main/scripts/train/olmo3/README.md .
