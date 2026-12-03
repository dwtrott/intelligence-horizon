# Raw item provenance failure and paired competence diagnostics (2026-12-01 UTC)

CI run [46743581131](https://github.com/dwtrott/intelligence-horizon/actions/runs/46743581131) failed its intended estimator-equivalence gate, not acquisition. Job 142987040667 downloaded the two training-side Minerva Math files (grpo_n8, steps 250/300) at raw revision 60221d1033262a41896415e41fff07b5205490c5. Exactly 272 unique problem/ground-truth hashes match across checkpoints; all 64 scores per item are binary. Artifact 15539836154 ZIP SHA256 9484af034058afdb4048cf8330626d3267f517fc78034f782783c33e7b775887 matches runner upload digest. Aggregate revision a9324366cf9e24e53b8274ba9db92010395812ed, artifact 15465143457, Minerva CSV SHA256 ff6dd28f7b0e283ea17cd65ff73d012d8e25cfc1064382828172abf2d94881c5 matches archived inventory. Independently selected the exact experiment/step/k rows; not a copy/paste wrong-run expectation.

| Step | Raw pass@1 | CSV pass@1 | Raw pass@2 | CSV pass@2 |
|---|---:|---:|---:|---:|
| 250 | .224781710 | .267520680 | .313707254 | .360695320 |
| 300 | .228687960 | .271541820 | .316594086 | .361450309 |

Raw correct counts 3913/3981 of 17408; CSV implies 4657/4727. The pass@1 mismatch cannot be explained by a different finite-sample pass@2 formula. Do not join the two sources, retune to make them agree, or infer which is authoritative. Different generation or scoring provenance is possible but unverified. Prior aggregate-only analyses remain labeled aggregate-only; this audit does not invalidate their internal backtests.

## Paired diagnostic, exploratory only

Under independent Bernoulli draws within and between checkpoints, let p_hat=c/64 and q_hat=c(c-1)/(64*63). The unbiased estimate of mean squared latent item change across the fixed benchmark is mean(q_a+q_b-2*p_a*p_b). This equals the observed squared change minus the estimated finite-sample noise. Exact conditional Fisher tests for equal probabilities per problem, Holm correction across all 272 tests at alpha=.05 (arbitrary cross-item dependence allowed if individual p-values valid).

- Mean raw pass@1 change +.00390625; 97 items increase, 80 decrease, 95 tie.
- Observed mean squared item change .005584716796875; estimated sampling noise .0027629948463760504; corrected .0028217219504989496 (RMS .053119882817067185).
- 18 nominal p<.05, one survives Holm: 9/64 to 37/64, exact unadjusted p=3.5609984982520406e-7. Hash 14703027a7d36fe9527e7960070809a2620156c2ba3144723a965070e981253b. Not sustained emergence: two checkpoints only, provenance and independent sampling unverified.
- No prediction scores claimed. No new held-out raw responses read. No paid computation.

Reproduction: download Actions artifacts 15539836154 and 15465143457, then run:
```
python scripts/ada_item_pair_diagnostics.py github-actions-artifact-15539836154.zip github-actions-artifact-15465143457.zip ada_item_pair_diagnostics.json
```
Two local executions byte-identical output SHA256 422d0c51504a5f5bb78f2bbc72929b7a56a3c2684a52d8460c443de84b4e4a41; script Git blob b77d984a0a6330126ffae09a44f8e0ab215dc877 verified on commit 5427b459a4630da9be2da59beb5ba20c097d6c00. No independent execution of the new diagnostics claimed.

## Next gate (before any new held-out raw outcome acquisition)

Keep raw-only analysis in a separately versioned panel, never mix public aggregate target values with raw item-derived features as though equivalent. Obtain publisher documentation of raw evaluation sampling/grading/checkpoint lineage; compare paths and provenance metadata before scores. Freeze candidate coordinates and coverage from raw file metadata alone, retaining the previous 525 training cutoff, 100-step forecast horizon, and training/test run separation where supported. Require complete matched item identities, binary scores, equal response counts, explicit missingness, and independent-family status; no substitution of inspected runs to repair missingness. Restrict acquisition to bounded CPU and checksum verified artifacts; no GPU. Only then fit training-only item-level forecasts (persistence with binomial shrinkage, target-history trend, static distribution features, first/second one-sided derivatives), report predictive log loss and calibration on common held-out origins, and report per-run/time-block sensitivity separately from uncertainty over sampled responses. If metadata is insufficient, document the raw-only feasibility gap rather than claiming equivalence. Sustained transitions require at least three observed checkpoints and a frozen duration/threshold plus multiplicity controls; do not count individual problem tests as independent model-family emergence events.
