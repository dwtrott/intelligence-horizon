# Intelligence Horizon — December 6 scientific synthesis

**Snapshot:** c61cd575607411db949ccbfc2c78226f2c8a7bba. Companion to the [December 5 synthesis](../2026-12-05-consolidated-synthesis/README.md). This is a retrospective synthesis, not a new experiment or independent replication. PR #8 remains draft. All numerical comparisons below are transcribed from archived findings; no model is refit.

## Abstract

The project now distinguishes causal identification, forecast skill, critical-mode fidelity and deployable architectural efficiency. Real language-model panels show predictable domain trends but little reliable incremental gain from nonlinear cross-capability features over strong own-history/common-driver controls. Controlled recurrent systems exhibit designed interactions and critical phenomena and enable response-preserving reduction tests. Standalone trained compact digit classifiers demonstrate parameter and arithmetic savings with accuracy-response tradeoffs, not superiority of smaller LLMs. Aggregate equivalence and finite-query impossibility establish why empirical semantic coupling remains unidentified.

## 1. Language-model forecasting: persistence is necessary, not sufficient

![Forecast comparisons](forecast-comparisons.svg)

| Archived panel | Persistence MSE | Common/own-driver MSE | Nonlinear MSE | Interpretation |
|---|---:|---:|---:|---|
| DataDecide domain PPL, anchored | 1.806770e-6 | 3.860476e-7 | 3.857797e-7 | 78.65% below persistence; only 0.0694% below matched anchored null |
| DataDecide larger sizes, anchored | 1.485361e-6 | 6.75219e-7 | 7.50019e-7 | Nonlinear 11.08% worse than matched anchored null |
| Matched DataDecide contrast | 4.438507e-7 | 3.076060e-7 | 3.488818e-7 | Nonlinear 13.41% worse than own-state |
| Family-held-out contrast | 4.438507e-7 | 3.362020e-7 | 4.600935e-7 | Full nonlinear worse than persistence and null |
| Downstream endpoints | .0009711355 | .0009379358 | .0009468667 | Full mixed loses to own-state; compact .0009342428 |
| Pythia paired corpus | .000271613 | .000307828 | .000634239 | Persistence wins |
| Pythia seven-size rolling | .000250127 | .000292691 | .000268010 | Mixed improves null but loses to persistence |
| Pythia stacked | .000250126623 | .000249031868 | .000242645206 | Null/mixed stacks; small uncertain improvement |

DataDecide PPL is an independent published archive relative to Pythia, but the several DataDecide analyses reuse it. Its bounded coordinate 1/(1+log PPL) is a domain-loss proxy, not downstream semantic intelligence. Downstream endpoint analysis contains 1,104 targets and 97 score-change events; proxy beats persistence by 3.87%, but own-state is nearly as good. Family-held-out contrast compactification reduces full MSE 23.47% with 75% fewer features, yet loses to common driver by 4.73% and loses in every family. This is observational feature reduction, not network compression. The 3,146 domain targets of the initial DataDecide analysis include only 13 events; in the larger-size study the event prevalence baseline beats learned residual calibrators. Domain/task rows are dependent.

The Pythia mixed stack reduces persistence MSE 2.99%, and null-stack MSE 2.56%; its selected mixed weight is positive in only 2/14 fits. All reported paired size-bootstrap comparison intervals include zero; all stacks lose to persistence at the later 113k origin. The separate held-seed aggregate study also favors additive correction over nonlinear (nonlinear 31.42% worse), with only seven events. Neither these results nor the prior December 5 Fluid/TaskWeb results support a universal nonlinear forecast advantage.

### Shrinkage theorem
For baseline b, correction d and residual e=y-b, the squared-error improvement of b+lambda d is 2 lambda <e,d> - lambda²||d||². The optimal weight on [0,1] is clip(<e,d>/||d||²,0,1) when d is nonzero. A predictive direction can therefore be useful after shrinkage while its unshrunk version loses to persistence. Positive weight does not identify a causal interaction. Moreover a convex mixture of stable nonlinear maps need not be stable: tanh(Ax), tanh(Bx), A=[[0,3],[0,0]], B=[[0,0],[3,0]], each reaches zero after two steps, while their mean has origin multipliers +/-1.5. Common contraction in the same norm suffices, but predictive stacking alone does not preserve dynamics.

## 2. Identifiability and criticality

December 5 exchange symmetry proved that self-only and cross-only dynamics can agree on every aggregate mean. December 6 extends this obstruction: for any finite state-query set, a smooth bump supported near an unqueried neighborhood of zero changes the origin Jacobian of tanh(Wx) to W+B without changing any queried values. Thus arbitrary smooth dynamics cannot be identified from finite exact interventions without regularity or structural constraints. For known tanh(Wx), inverse activation and full-row-rank selective pulses identify W in the noiseless case; bounded measurement noise gives entrywise intervals and an operator uncertainty radius, with abstention near saturation or inadequate stability margin.

Coordinatewise diffeomorphisms preserve off-diagonal derivative zero patterns and equilibrium spectra, but instantaneous spectra away from equilibrium and finite-time singular gains need not be invariant. Thus benchmark coordinate transformations must not be interpreted as changes in actual dynamical criticality.

An aggregate predictor can be exactly closed while hiding an unstable mode: F(s,d)=(a s,tanh(k d)), |a|<1, P(s,d)=s. The quotient never observes the transition at k=1. For observable projection, the Bayes squared-error gap between full and aggregate information is the expected squared difference of their conditional means. This measures predictive information, not causation. Matching runs or removing recorded drivers cannot exclude unrecorded common causes.

## 3. Controlled recurrent systems: preserve transition mechanisms, not only spectra

The gain-pitchfork, quintic-criticality, flip-oscillatory, signed-critical-measurement and normal-form-transfer studies distinguish equilibrium spectra from nonlinear branch coefficients. The controlled examples are constructed gain sweeps using specified maps or transformed trained Wine weights, not naturally occurring LLM transitions. The gain-pitchfork near-linear pulse forecast barely distinguishes additive and nonlinear predictors; in the signed/quintic cases mixed terms substantially improve point prediction, but event gains are weak or absent. At gain 1.005 the flip/oscillatory dual critical-coordinate reduction has 0.05116% mean relative late-amplitude error vs 9.5076% for orthogonal projection across five matrices; at 1.02, 0.18609% vs 9.6973%. These are deterministic comparisons conditional on five constructed systems, not population estimates.

Preserving the critical eigenvalue alone does not preserve the sign or magnitude of the nonlinear normal-form coefficient. A reduced model can match linear stability and reverse a bifurcation. Exact state closure can discard unobservable critical modes; preserving the relevant unstable/critical subspace and nonlinear response jets is an additional requirement.

For rank-one interconnected modules, the Schur determinant identity factors the characteristic determinant outside diagonal-block spectra into det(zI-A) det(zI-D) [1-G1(z)G2(z)]. With stable isolated blocks and loop sup norm <1 on the unit circle, the collective system is stable. Stable isolated components can nevertheless be collectively unstable. Preserving channel transfer functions and their error margins is more targeted than preserving hidden state variance.

![Feedback reduction](feedback-reduction.svg)

In ten constructed pairs from archived Wine matrices, rank-2 balanced reduction makes 27/1610 wrong binary stability decisions versus 115 for response PCA, including one versus 71 false-stable decisions. Rank-4 balanced makes one error versus eight for PCA. Rank-1 balanced is worse in total errors than PCA (139 vs 133), despite lower sampled loop error. Across all 7,472 certified full/reduced unstable counts none disagree; rank-4 balanced certifies 1,395/1,610. Certification uses full response bounds, not a deployable reduced-only oracle.

Multichannel finite noisy pulse study: zero incorrect among 3,310 numerically certified counts, but only 10.67% coverage of 31,032 scored repeated count predictions; 59/490 reference targets unresolved and excluded. Distinguish abstention from accuracy. Finite frequency grids need explicit interpolation/tail margins, and floating-point SVD is not rigorous interval arithmetic.

## 4. Architectural compactification: actual standalone students

![Standalone response tradeoff](standalone-tradeoff.svg)

For a phase-varying projection Pi, tangent error satisfies the exact orthogonal decomposition e_(t+1)=(I-Pi_(t+1))J_t p_t + Pi_(t+1)J_t e_t. Projection leakage and propagation of prior errors are separate. For an initial isotropic intervention and full subsequent propagation, stacked readout operator L yields the Gramian L^T L; retaining its leading r eigenvectors minimizes expected initial readout error. This does not optimize repeated projection or clean accuracy.

On the reused digits panel, rank-8 adaptive Gramian oracle response MSE .06019319 vs response PCA .20789122 (71.05% reduction); all three teachers improve. The conditional image-bootstrap improvement interval [.1404017,.1557340] is not inference over independently sampled teachers. The methods have different information budgets. Clean standalone rank-8 Gramian accuracy 85.56% vs clean PCA 92.13%, mixed basis 90.56%, teacher 95.19%. Rank-12 mixed achieves 95.09% but theoretical MAC count exceeds teacher by 2.89%. Adaptive cached maps may increase stored scalars even while reducing live state. Oracle response fidelity is not standalone response fidelity.

The next study trains actual teacher-independent students with matched odd coefficients within architecture:

| Model | Clean accuracy | Pulse MSE | Trainable scalars | Estimated final-only MACs |
|---|---:|---:|---:|---:|
| Teacher | 95.1852% | reference | 1066 | 5808 |
| Projected8 paired | 93.4259% | .185923 | 690 | 4496 |
| Projected8 odd | 94.2593% | .233128 | 690 | 4496 |
| Width12 paired | 86.2037% | .651261 | 394 | 1896 |
| Width12 odd | 88.2407% | .734636 | 394 | 1896 |

Projected paired loss improves pulse MSE 20.25% over odd-only and wins across three fixed teacher seeds, but sacrifices clean accuracy. Projected students reduce trainable parameters 35.27% and estimated matrix MACs 22.59%; width12 reduces MACs 67.36% with larger accuracy loss. No live teacher is needed. These are genuine smaller recurrent implementations, not demonstrated equal-latency advantages. The objective reversal from earlier odd-only experiments is specification dependent.

Budget ensemble: supervised width15 pair scores 1024/1080 vs teacher 1023/1080 (conditional difference interval -1.38889 to +1.48148 percentage points); no superiority or equivalence established. Pair uses 1070 vs 1066 scalars, 5370 vs 5808 MACs, 240 vs 192 activations. Thus it is not parameter compression and meets only a matrix-MAC ceiling. Distilled pair improves response MSE 5.72% vs supervised pair but loses 2.13 percentage points of accuracy.

Coupled versus sham rank-one modules: equal aggregate accuracy 94.4444%, coupled final selective cross response .251645 vs zero by construction in sham. Coupled uses 1028 vs teacher 1066 trainable parameters, estimated 5208 vs 5808 structured MACs, but more nonlinear units; implementation actually constructs a dense block matrix. No measured latency reduction or semantic coupling claim.

For known tanh(Wx+c), rank(W) is the minimum linear retained dimension for exact full next-state reconstruction on an open domain: W=AB gives z=Bx and z'=B tanh(Az+c); differentiation proves necessity. Dense factorized recurrence saves matrix MACs only when 2nr<n². Actual readouts, activations, storage and latency must be counted. This is not a bound on task-specific or nonlinear representations.

## 5. Research position and falsification criteria

**Established mathematics (restricted assumptions):** aggregate equivalence, finite-query nonidentifiability, conditional-risk and shrinkage identities, feedback transfer stability bounds, response projection error and exact rank factorization, distinction between spectral and nonlinear normal-form preservation. These specialize standard mathematics; not Lean-certified or blanket novelty claims.

**Measured evidence:** strong domain trend forecasts; weak incremental cross-capability forecast skill; controlled recurrent response fidelity gains; real small standalone classifier parameter reductions accompanied by task tradeoffs. Simulated noisy pulses and constructed dynamical maps are positive controls, not measurements of semantic intelligence.

**Conjecture:** intelligence can be compactified by preserving task-relevant intervention channels, critical modes and nonlinear response jets at fixed realized computation. Test against conventional compression and strong own-history/common-driver forecasts with independent data, selective interventions, validation-only selection, calibrated uncertainty and matched actual budgets. Reject incremental predictive or architectural claims if the proposed methods fail these comparisons. No new experiment is launched by this report.

The effective dimension of intelligence is not established by benchmark PCA, transfer-matrix rank or the width of a toy recurrent network. We propose defining it relative to a specified family of operations, causal responses, timescales, outcomes and error tolerances. This is a research principle, not a demonstrated universal law.

## 6. Provenance and limits

Snapshot is pinned above. The December 5 synthesis is preserved. The 22 December 6 findings were retrieved; most were reviewed via extracted sections, with detailed reading of key forecasting and architecture reports. This synthesis is selective, not an exhaustive proof audit. Numeric figures use selected values transcribed from the archived findings, not an independent rerun of underlying raw datasets. No independent SVG visual rendering performed. Reused datasets, shared seeds, retrospective decisions, conditional bootstrap intervals and incomplete calibrations restrict generalization. The original studies contain their own protocols, figures, verification status and limitations. No new experiments, training or paid compute undertaken for this report.

## Source index

- [adaptive-response](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-adaptive-response/findings.md)
- [blackbox-stability](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-blackbox-stability/findings.md)
- [budget-ensemble](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-budget-ensemble/findings.md)
- [contrast-stacking](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-contrast-stacking/findings.md)
- [coupled-budget](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-coupled-budget/findings.md)
- [cross-size-proxy](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-cross-size-proxy/findings.md)
- [datadecide-perplexity](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-datadecide-perplexity/findings.md)
- [endpoint-transfer](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-endpoint-transfer/findings.md)
- [family-transfer](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-family-transfer/findings.md)
- [feedback-transfer](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-feedback-transfer/findings.md)
- [flip-oscillatory](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-flip-oscillatory/findings.md)
- [gain-pitchfork](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-gain-pitchfork/findings.md)
- [gramian-response](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-gramian-response/findings.md)
- [matched-contrast](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-matched-contrast/findings.md)
- [mimo-pulse-certification](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-mimo-pulse-certification/findings.md)
- [normal-form-transfer](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-normal-form-transfer/findings.md)
- [paired-corpus-contrast](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-paired-corpus-contrast/findings.md)
- [pulse-realization](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-pulse-realization/findings.md)
- [quintic-criticality](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-quintic-criticality/findings.md)
- [rolling-size-panel](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-rolling-size-panel/findings.md)
- [signed-critical-measurement](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-signed-critical-measurement/findings.md)
- [standalone-response](https://github.com/dwtrott/intelligence-horizon/blob/c61cd575607411db949ccbfc2c78226f2c8a7bba/research/2026-12-06-standalone-response/findings.md)
