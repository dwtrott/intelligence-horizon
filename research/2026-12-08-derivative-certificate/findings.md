# 2026-12-08 — Derivative certificates and a negative compactification result under library mismatch

Parent 8a7e58c, draft PR #8. Protocol 3a8c9082ff2665d338e934cb20624b87639cfefd and source eea98a245fe574303cf4b102f66ca76ad2838253 preceded scoring. This milestone is synthetic, not fresh LLM evidence. No paid compute.

## 1. Structural and stability assumptions

At fixed mu consider F(x,y)=(x+x(1-x²)(mu+a x²+b y²+d x⁴+e y⁴+f x⁶+g y⁶), .7y+.3x). If |mu|+|a|+|b|+|d|+|e|+|f|+|g|<=.5 then [-1,1]² is forward invariant: for x>=0, x[1-(1-x²)/2]>=0 and x+x(1-x²)/2<=1; odd symmetry in x handles x<0 and the y update is convex. All five parameter sets satisfy the bound throughout training and test. Learned maps clip the bracket to ±.5. At the origin the Jacobian is [[1+mu,0],[.3,.7]], locally asymptotically stable for -2<mu<0 and unstable for mu>0. At mu=0 the center tangent is y=x, and the odd smooth center manifold has y=x+O(x³). Effective cubic c=a+b, nonzero c and transverse crossing justify the local pitchfork type (negative supercritical, positive subcritical), not global stability. At c=0 no cubic classification is justified; higher-order center terms are necessary. This is a discrete signed-coordinate model, not a benchmark score or actual LLM state. The common-driver null for x excludes y-dependence, not the x-to-y path. A nonzero b identifies one particular cross derivative; b=0 does not exclude higher-order coupling. A matched reset intervention at fixed x and driver is required, not mere correlation along an observed trajectory. Hidden common causes and violations of exclusion restrictions invalidate causal interpretation outside this controlled model.

## 2. A two-scale derivative certificate

At mu=0, for reset y=x define z(h)=[F_x(h,h)-h]/[h³(1-h²)] = c+D h²+E h⁴ with D=d+e, E=f+g. For reset y=0, the analogous quantity is a+d h²+f h⁴. Their difference identifies b+e h²+g h⁴. If each measured next x has additive error at most eta, z has error at most n(h)=eta/[h³(1-h²)], and the contrast at most 2n(h). These formulas require known exact prepared state, driver and boundary factor.

With R=(4 z(h)-z(2h))/3 the quartic bracket contribution cancels exactly, and the remaining bias is -4E h⁴. Given known |D|<=Dmax, |E|<=Emax, the two valid intervals have centers z(2h) and R, and radii

    r_single = 4 Dmax h² + 16 Emax h⁴ + n(2h)
    r_R = 4 Emax h⁴ + (4n(h)+n(2h))/3.

For feedback contrasts double the noise terms and use bounds on e,g. The code uses common Dmax=.14 and Emax=.06 for both. A sign is certified only if its interval excludes zero. Intersection of the two valid intervals is valid without independence; this is a proposed improvement, not scored. The asymptotic balance is h~eta^(1/7) for fourth-order bias plus cubic signal noise, versus eta^(1/5) for second-order bias. Constants and maximum admissible h matter; smaller amplitude is not uniformly better.

Compactification: if reduced and full maps share the same critical root, symmetry and center tangent, preservation of c is sufficient for local nondegenerate pitchfork type, not transient trajectories or higher-order behavior. If a certified interval I for c excludes zero, constraining a surrogate's sum a_hat+b_hat to I guarantees that sign under these assumptions; training can still optimize full-state rollout accuracy within I. A projected state-only model cannot reproduce independent y resets when F_x varies on fibers. These are local dynamical constraints, not bounds on neural parameters or FLOPs.

## 3. Executed certificate experiments

3,840 trials (5 systems x 4 amplitudes x 3 noise bounds x 64 seeds); 15,360 reset measurements and 15,360 interval inclusion checks across the two estimators and two coefficients. Zero numerical inclusion violations, zero wrong signs and zero signs issued for true zero in these constructed cases. Among 3,072 nonzero cases for each coefficient:

| Estimator | c correct certificates | b correct certificates | c mean absolute error |
|---|---:|---:|---:|
| Single amplitude | 2851 (92.81%) | 2610 (84.96%) | .01123573 |
| Richardson | 2496 (81.25%) | 2179 (70.93%) | .12030566 |

At eta=1e-8,h=.12, c MAE is .00162607 single vs .000007522 Richardson (216x lower). At eta=1e-4,h=.12, coverage is 256/256 vs 64/256, respectively. At eta=1e-4,h=.04 Richardson certifies none. Thus removing approximation bias can make practical identification worse, because the small-scale cubic signal amplifies noise. Deterministic intervals with known prior bounds, not statistical confidence intervals; floating-point checks are not interval arithmetic.

![Executed certificate coverage](certificates.svg)

## 4. Held-out compact surrogate comparison

240 fits (5 systems x 2 noise levels x 24 seeds), 28,800 test trajectories, held-out drivers and independent reset streams. True generator has sextic bracket terms intentionally absent from both full and compact models. Full and ordinary fit use 164 noisy labels including four reset labels, derivative-only compact estimator uses the same four reset labels but discards other 160; hence the data are available equally but the methods do NOT use equal information efficiently. Driver coefficient, boundary factor, symmetry, equilibrium and y-map given. No test labels accessed until forecasts generated. Full bracket 4 learned coefficients, compact 2. Both state coordinates retained. All models free-run 12 steps; historical is a constant train-label mean, persistence initial x. Binary change-event forecasts (absolute change >=.05) use hard 0/1 decisions; Brier here equals misclassification fraction, not calibrated event uncertainty.

| Model | One-step MSE | 12-step MSE | Hard Brier | c MAE |
|---|---:|---:|---:|---:|
| Full 4-term | 1.42718e-8 | 6.68466e-7 | .001146 | .002569 |
| Ordinary compact 2-term | 1.61674e-6 | 7.43056e-5 | .011424 | .013921 |
| Derivative-only compact 2-term | .00180471 | .03597822 | .094479 | .216947 |
| Own-state null 2-term | 1.01742e-5 | .00025622 | .009757 | .013687 |
| Persistence | .00042559 | .04957719 | .883750 | n/a |
| Historical mean | .27441056 | .33259992 | .083715 | n/a |

Derivative-only compact loses to ordinary compact on endpoint MSE in all ten system/noise cells, overall by 484x. Stratified descriptive paired seed resampling of ordinary-minus-derivative MSE: [-.03992075,-.03194527]. Full vs derivative: [-.04013672,-.03176401]. Derivative-only model also has much worse cubic coefficient error than ordinary compact. It beats persistence on pooled MSE, but not in the high-noise cells; hard event error worse than historical average. High event prevalence makes persistence hard Brier particularly poor. Full is best overall; in the feedback-free control at higher noise the own-only null beats full on endpoint MSE. Full and ordinary predictions can be accurate without accurate cubic coefficient, but the derivative-only estimator does not solve this under tested noise. The earlier exact-dictionary sparse superiority does not generalize to this library-mismatch experiment.

![Executed held-out forecasts](forecast.svg)

The important failure is treating a noisy local derivative estimate as a complete surrogate. Falsifiable next protocol: use all reset and ordinary labels, enforce sign only when a valid interval excludes zero, otherwise abstain or use interval-weighted penalty; compare unconstrained and constrained fits at identical coefficient budgets and with reset labels available to both. Test uncertainty coverage, interaction contrast, derivative error and independent full-state rollouts under more severe mismatch. No speed/latency/energy measured; source evaluator calculates all polynomial terms even for sparse coefficient arrays. No actual parameter or compute reduction in neural architectures demonstrated.

## 5. Real data status

The previous independent GLUE held-corpus study (../2026-12-07-glue-corpus-transfer/findings.md) still gives a negative result for mixed interaction forecasts versus common driver and persistence; no tuning on that panel here. Rechecked the public ElementalTask paper-artifacts metadata (https://huggingface.co/datasets/elemental-tasks/paper-artifacts/blob/main/DOWNLOADS.md): trajectory archive 0.40 MB ZIP, 38,889 observations reported in README. Repository results directory could not be opened via web this run; archive not acquired or scored. OLMo stage-two seed configurations and DataDecide item-level evaluation archive remain candidates. No fresh empirical forecast, causal capability coupling, LLM bifurcation, or matched-budget architectural superiority in this milestone.

## 6. Reproduction and decisions

Refetched immutable source executed in JS; summary, five certificate partitions, five fit-trial partitions and two SVG strings reproduced verbatim (audit.json). Node CLI wrapper would write unpartitioned cert.json and trials.json; archived partitions are filtered by system index. All trajectories are reproducible from fixed seeds; per-trajectory predictions not individually archived. No standalone Node filesystem execution, SVG visual rendering or separate mutation audit. Seed streams are deterministic LCG (not statistically certified independent random generators). Numeric inclusion checks use tolerance 1e-10. I chose the five maps, known coefficients and driver, noise bounds, amplitude grid, limited derivative-only training design, library and fixed ridge before scoring. No post-hoc tuning. This negative result motivates uncertainty-aware joint fitting rather than relying on the derivative-only baseline.
