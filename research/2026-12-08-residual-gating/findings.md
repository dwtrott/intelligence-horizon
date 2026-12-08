# 2026-12-08 — Critical-core residual gating and a nested empirical interaction test

Parent 1ca6e50a4b289ae3dc685087b64fb233c8334b34; frozen protocol 469966c4, synthetic source 76625abb, empirical source 8e8c179. No paid compute. Companion to the revised preprint; this milestone is subsequent to its snapshot.

## 1. Mathematical results

Use x'=x+x(1-x²) clip(mu+G(x,y),-.5,.5), y'=.7y+.3x. The full unclipped polynomial satisfies |mu|+sum |coefficients|<=.5 throughout the prescribed drivers. Both maps preserve [-1,1]^2 because r+.5r(1-r²)<=1 for 0<=r<=1 and y' is convex. At origin and frozen mu locally inside clipping, J=[[1+mu,0],[.3,.7]]. For -2<mu<0 within unclipped regime both eigenvalues inside the unit circle; for mu>0 origin unstable (within regime). At mu=0 simple +1 crossing, odd symmetry, center tangent y=x, and cubic c=a+b give local supercritical (c<0) or subcritical (c>0) pitchfork; c=0 inconclusive. No autonomous stability inference from nonstationary benchmark scores.

Define compact core G0=a_r x²+b_r y² and residual R=d_r(x⁴+y⁴)g(x²+y²), where g is smoothstep of clip((s-.25)/.5,0,1). Near zero R vanishes identically. More generally, any locally smooth even residual O(||(x,y)||⁴) cannot change the cubic on the center manifold or the critical Jacobian in this family. This is not enough for global dynamics or basin preservation. Exact Markov projection onto x fails when F_x varies over reachable y at fixed x,mu; independent y resets at fixed x,mu test this conditional own-state null, assuming driver exclusion. A mixed product in a regression is not evidence of causal feedback.

For a true residual d x⁴+e y⁴+f x⁶+g y⁶, in the gate-off region x²+y²<=tau<=1, let D=|d|+|e|, E=|f|+|g|, and delta=max(|a-a_r|,|b-b_r|). Then |x'-x'_r|<=sqrt(tau)[delta tau+D tau²+E tau³], using |x(1-x²)|<=sqrt(tau) and nonexpansive clipping. For exact core the leading gate-off state discrepancy is at most D tau^(5/2)+E tau^(7/2). The bound concerns one step at identical states, not autonomous long-horizon fidelity. With a uniform Lipschitz L for the full map on a domain and one-step defect eps throughout it, the usual telescoping bound is eps sum_{j=0}^{T-1}L^j for matched initialization; a gate-off bound alone cannot be substituted along a trajectory that leaves the gate-off region.

### Residual profiling and criticality cost
For a ridge objective in critical core coordinates u and residual coefficients v, write the positive-definite quadratic part as blocks A,B,C with linear terms p,q (objective w^T H w - 2 h^T w + const). For fixed u, v=C^{-1}(q-B^T u). Profiling v gives curvature S=A-B C^{-1} B^T>0 and linear term p-B C^{-1}q. Hence the exact cost of a single certified interval ell^T u in I relative to the augmented unconstrained optimum u* is dist(ell^T u*,I)^2/(ell^T S^{-1}ell). Proof is substitution followed by metric projection, as in the previous milestone. Since S<=A, S^{-1}>=A^{-1}; at a *fixed scalar displacement*, residual flexibility can only lower the additional quadratic cost. The optimum u* changes, however, so the actual interval cost relative to each model's unconstrained optimum need not decrease. With unchanged penalty on the old coefficients, the optimal constrained training objective cannot increase when adding residual features, since v=0 is feasible. Neither fact guarantees improvement on unseen trajectories. This applies to linear-in-coefficient residual bases, not arbitrary learned gates.

Gate activity is not compute savings. In an ideal implementation skipping a residual of cost C_R when inactive, mean incremental cost over the core is C_gate+p C_R, where p is activation fraction, plus dispatch/memory overhead if not included in C_gate. Relative to always computing the residual, savings require overhead < (1-p) C_R. The code here computes every feature densely, so p is only a potential skip rate. Existing conditional-computation precedent: Szatkowski et al., D2DMoE (NeurIPS 2024), https://proceedings.nips.cc/paper_files/paper/2024/hash/4c2092ec0b1370cce3fb5965ab255fae-Abstract-Conference.html, explicitly evaluates dynamic execution and speedup, unlike our scalar experiment.

## 2. Executed synthetic comparison
7 new constructed coefficient vectors x 3 noise levels x 24 seeds = 504 training replicates, 48,384 held-out trajectories. All fitted methods use identical 164 labels; independent reset streams and test drivers. Interval intersection as in prior, 1,008 inclusion checks, 621 nonzero sign certificates across c and b, zero incorrect issued certificates at numerical tolerance. Floating-point not outward-rounded. Closed interval constraints preserve nonzero sign when certified; point-sign accuracy is separate. Both states retained, 2/3/4 fitted bracket coefficients, known symmetry/driver/memory. Fixed gate and tied residual, not an optimized learned architecture.

| Method | 12-step MSE | Hard Brier | c MAE | b MAE |
|---|---:|---:|---:|---:|
| Full 4 | 7.99731e-7 | .0006614 | .004946 | .004679 |
| Ordinary 2 | .000076588 | .008453 | .020430 | .027690 |
| Joint 2 | .000282762 | .020213 | .011407 | .017086 |
| Ordinary 3 | .0000205585 | .005353 | .005524 | .024087 |
| Joint 3 | .0000525555 | .007172 | .005900 | .016310 |
| Gated 3 | .0000195200 | .004940 | .009338 | .024398 |
| Gated joint 3 | .0000564787 | .007068 | .007679 | .016092 |
| Own-state null | .000781959 | .018167 | .103289 | .055714 |
| Persistence | .0514042 | .905320 | n/a | n/a |
| Historical | .350917 | .065311 | n/a | n/a |

Gated joint 3 reduces MSE 80.0% vs joint 2, but adds a coefficient. At identical 3-coefficient budget, gated joint is 7.46% worse than ungated joint and 2.75x ordinary 3. Gated unconstrained is 5.05% better than ordinary 3, with worse c MAE; this is not evidence that the gate preserves better mechanisms. Gated joint reduces b MAE vs gated unconstrained by 34.0% and c MAE by 17.8%, but endpoint error rises 2.89x. Full dominates overall. Stratified paired seed bootstrap (fixed system/noise strata, not population CI): gated minus ordinary 3 [-1.27243e-6,-8.06589e-7]; gated joint minus joint 3 [3.53558e-6,4.34136e-6]; gated joint minus ordinary 3 [3.31577e-5,3.90139e-5]. Gate active 61.15% of gated joint rollout updates. The 38.85% inactive fraction is not measured savings. Hard Brier is misclassification fraction for abs(change)>=.05, not calibrated probability of bifurcation.

![Executed synthetic MSE plot](forecast.svg)

## 3. Real data: nested ElementalTask product test (retrospective)
Same 28 upstream CSV files, 490 scores, four models in three families and 99 eligible chronological held-family forecasts as prior, 15 change events. Source provenance remains older public pivot archive, not reviewed full dataset. See prior findings and Liu et al. arXiv:2604.08510 https://arxiv.org/abs/2604.08510. In the original analysis, mixed features added relevant pair main effects and their product simultaneously. This reanalysis isolates the incremental product feature, keeping common-driver/own-state, aggregate, and pair levels unchanged. Same ridge and clipping; product added as one extra feature (not matched effective degrees of freedom). Destination label mutation check 594 method predictions/probabilities unchanged with refitting. This is the same previously scored panel, not fresh independent evidence. The three-family bootstrap support is the full min/max over 27 ordered resamples, not a population CI.

| Method | All MSE | Excluding flat task MSE | All Brier |
|---|---:|---:|---:|
| Persistence | .001690631 | .002535947 | .151178 |
| Historical | .312425874 | .059860223 | .178819 |
| Common | .122883144 | .022563933 | .328075 |
| Aggregate | .118100288 | .024193787 | .301997 |
| Additive pair | .060111602 | .024764613 | .331912 |
| Pair plus product | .068648117 | .038121596 | .331697 |

Adding product worsens family-balanced MSE by 14.2% overall, 53.9% excluding the previously flagged flat task (no refit for exclusion). Only OLMo has a tiny all-task improvement from product. Additive-minus-mixed MSE resample support [-.0259560,.000381166]; excluding flat [-.0400309,.0000121828]. Brier improvement from product vs additive is negligible on all tasks and reverses excluding flat (.249507 additive, .257031 mixed). Persistence still best MSE in all families and best pooled Brier. No fresh predictive or causal coupling advantage; prior apparent mixed-over-common improvement was not an interaction-only effect. This does not refute endogenous coupling: hidden drivers, measurement anomalies and restricted features remain plausible explanations. No item-level uncertainty, independent seeds or intervention on LLM training. For future work, use reviewed archive with disjoint model families, preregister additive vs product contrasts, and randomized data-mixture interventions matched for compute and own-state starting values. No fresh independent data acquired this run.

![Executed nested empirical MSE plot](empirical.svg)

## 4. Verification and next decision
All nine synthetic and three empirical outputs reproduced byte-for-byte from separately refetched source and (empirical) raw archive; see audits. Standalone Node CLI and SVG visual rendering not verified. Synthetic code generates forecasts before truth, but no full pipeline mutation test there. No hardware timing, energy, model-parameter speedup or actual LLM criticality established. I selected the new constructed systems, gate thresholds, residual basis, split, and reuse of previously observed empirical tasks; all before current scoring, not before the prior pilot. This is a negative result for the primary matched-budget gate/constraint combination. A next discriminating test is residual basis selection using training-only validation, with separate far-field basis capacity and an independently measured runtime budget, compared against ungated residuals and flexible nulls. Do not keep adjusting the already observed ElementalTask holdouts; acquire independent data or independent interventions first.
