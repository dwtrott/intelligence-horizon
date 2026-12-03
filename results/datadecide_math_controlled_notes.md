# Controlled mathematical forecasting: executed negative result (2026-12-03)

Refs #1, #2, #6, #7. Frozen protocol 34cae4c. The first CI run [47177566434](https://github.com/dwtrott/intelligence-horizon/actions/runs/47177566434) failed before fitting: the validation CSV step string '1250.0' was not accepted by int(). Commit 906d5f3 accepts exact integral decimal representations, rejecting nonfinite, negative and fractional coordinates rather than rounding. Ten local parser cases passed (including 9007199254740993.0 and fractional rejection). No changes to the split, features, estimator, regularization or outcomes.

## Executed results

[Successful run 47182279072](https://github.com/dwtrott/intelligence-horizon/actions/runs/47182279072); [full artifact 15765220501](https://github.com/dwtrott/intelligence-horizon/actions/runs/47182279072/artifacts/15765220501). See datadecide_math_controlled_summary.json and datadecide_math_controlled_contrasts.svg. 352 fitting origins in 29 trajectories, 117 later held-out origins in nine trajectories from seven corpora (two broad corpus families). Fit sizes 300M:110, 530M:98, 750M:144. All test origins are 530M. The outcome is fractional college-math accuracy, with binary cross entropy and expected item-level Brier loss; not a probability of attaining a capability threshold.

| Model | Log loss | Brier | Bias (pp) |
|---|---:|---:|---:|
| Historical mean | .456105063 | .141292274 | -.2957 |
| Persistence | .457244995 | .141608547 | -.2564 |
| Target trend | .464156580 | .143254106 | -.2209 |
| Loss | .456834492 | .141494758 | +.1501 |
| Loss + compute | .456788148 | .141481566 | -.0507 |
| Controls | .456501212 | .141401846 | -.3916 |
| Static | .456602299 | .141429522 | -.3513 |
| Velocity | .456750040 | .141470637 | -.4957 |
| Acceleration | .456817386 | .141489385 | -.5575 |

Run-bootstrap descriptive 95% bounds (log loss reduction, multiplied by 1000): static -0.1011 [-0.2641,0.0381]; velocity -0.1477 [-0.2705,-0.0348]; acceleration -0.0673 [-0.1586,0.0245]; full vs controls -0.3162 [-0.5828,-0.0898]. Corpus resampling preserves the negative sign of the velocity interval. Both broad corpus families show negative velocity and acceleration contrasts. Leave-one-run-out mean contrasts remain negative for every deletion; this is a retrospective descriptive diagnostic, not an independent split. Velocity and acceleration each improve 2/9 runs. Historical mean beats every fitted model. No derivative advantage.

Excluding all 530M training rows leaves 254 fitting origins. At unseen 530M, controls .456775641, static .456853396, velocity .457002837, acceleration .457184454; mean unchanged .456105063. This is a held-out intermediate size, not extrapolation to frontier scale or a scale-effect curve.

Observed test mean .17059829; every fitted controls/static/velocity/acceleration prediction lies in one 0.1-wide calibration bin. Calibration bias and Brier are interpretable but 10-bin reliability has low resolving power. The holdout derivative weight L1 norms are 2.77313203 and 24.41352782 in normalized 10-token/parameter units: bounded perturbations can be amplified much more strongly by acceleration. Actual holdout horizon is 10.81809 tokens/parameter; fitting range 10.24062–10.82171.

## Verification

CI arithmetic verifier passed with maximum discrepancy 1.41e-13. Downloaded actual artifact independently: ZIP SHA256 21399dbeed157b16bce5f1bf28099f89361cc71f45e5b657a7f6e532b701b4af; all three inner hashes match runner logs. Local independent Newton refit (scripts/refit_datadecide_math_archive.py) reconstructed features from archived histories, all twelve fitted models converged in five updates, maximum feature error 2.34e-14, prediction error 9.43e-9 and aggregate loss error 1.80e-10. Reproduce with OPENBLAS_NUM_THREADS=1 python scripts/refit_datadecide_math_archive.py github-actions-artifact-15765220501.zip. No independent raw source acquisition in the local verifier. Full CI artifact is time-limited (expires 2027-03-03); the numeric summary is permanent in Git.

## Next score-blind acquisition

Ai2 Signal and Noise archive https://huggingface.co/datasets/allenai/signal-and-noise and https://github.com/allenai/signal-and-noise documents OLMo2 end-of-training trajectories and generative math tasks (GSM8K variants, Minerva MATH-500), plus Paloma loss evaluations. The DataDecide portion overlaps our existing archive: exclude it for independent validation. Inspect only model/revision/metric names and checkpoint coordinates first, establish actual loss coverage and task scoring equivalence, freeze nonoverlapping training and testing trajectories, then acquire scores. Late-stage OLMo2 panels are useful for noise analysis but cannot establish first acquisition unless earlier histories exist. No new compute requested.

## Limitations

Single architectural suite; 9 related held-out runs and two broad corpus families; bootstrap intervals are descriptive and do not account for all training dependence. Estimated 6ND, not physical measured compute. Chronological reconstruction, not proof of historical score availability. Multiple-choice accuracy is not generative advanced reasoning or a true emergence event. No adjustment of the frozen experiment after outcome access. Full results reject the hypothesized incremental derivative benefit for this design, not a universal claim about every model family.
