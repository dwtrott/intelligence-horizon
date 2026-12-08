# 2026-12-07 — Held-dose extrapolation and sampling aliases in capability interactions

Parent 1ead815d48fd2fb1bae016045395c20cba726b9b; protocol e46e23478c37660a87854af94fb242eaa10ebcd9; code 751741cd2cfddd29ca1d244122b5d66694a3ce1a committed before scoring. Reused Marin SFT aggregate cells, not fresh confirmation. No paid compute.

## 1. Stricter empirical transfer

Previous Marin study trained on both 256→512 and 512→1024 dose transitions from other teacher families. That is held-family interpolation at a known target dose. Here fit only 256→512 from other families; test 512→1024 from held family. No 1024 targets from any family enter fitting or residual calibration. Same 8B base, 8 teachers, 5 benchmarks, 4 held groups; 40 targets, 5 absolute score changes >=.05. Source [Marin sweep](https://tecunningham.github.io/open-labs/chapters/11-marin.html), original CSV blob 0d6514740a20eff8130b4d120d6f72a5a9b5824e, previous aggregate results blob d2016b8842d9a41f4bc935da54e36188d26611a5. These are separate fine-tunes, not training time trajectories. Both dose increments double examples; remove constant dose and duplicate dose*own columns, retain standardized ridge 10 on remaining features. Historical drift from lower-dose transitions only. Fit and calibration never use held family. Residual event probabilities use leave-one-training-family-out residuals and Laplace smoothing, not measured transition frequencies in an autonomous system.

| Method | Family MSE x1000 | Pooled MSE x1000 | Family Brier | Family log loss |
|---|---:|---:|---:|---:|
| Persistence | 1.015454 | .860933 | .116758 | .397186 |
| Historical score mean | .980504 | 1.134941 | .142929 | .434441 |
| Historical drift | 2.081064 | 1.176251 | .131219 | .390978 |
| Flexible common driver | 2.498950 | 1.408040 | .159213 | .485154 |
| Aggregate proxy | 2.436758 | 1.400852 | .136138 | .403814 |
| Mixed interaction | 2.603822 | 1.484874 | .162579 | .488639 |

Mixed is 4.20% worse than common in family MSE, 6.86% worse than proxy, 156.42% worse than persistence and 165.56% worse than historical mean. Mixed loses to common and proxy on point MSE in all 4 groups (previous interpolation study favored mixed against both in all 4). Mixed is worst in pooled and balanced MSE, Brier and log loss among the six methods. Persistence is best pooled on all three metrics; historical mean, persistence and historical drift respectively win family MSE, Brier and log loss. The Kimi group contributes much of the large point loss. These results test a stricter information boundary on the SAME known outcomes, not independent replication, and cannot isolate the cause of reversal (training dose, sample reduction and feature design changed together).

Exhaustive ordered four-group bootstrap gives common-minus-mixed family MSE range [-.0002019913,-.0000406364]; persistence-minus-mixed [-.00347699,+.000175875]; common-minus-mixed event log-loss [-.0580521,+.0510826]. These are descriptive 95% percentile ranges over four dependent groups, not calibrated population CIs. Five events are insufficient for reliable event calibration. Scoped destination mutation changes ALL 1024 outcome values in the archived cells to 1-y; all 240 point/probability pairs remain identical. It is not a complete raw-pipeline audit.

![Actual held-dose forecast plot](summary.svg)

## 2. Measurement sensitivity for fixed forecasts

For baseline prediction a, mixed prediction b and unknown true score y, the paired squared-error advantage of mixed equals (a-y)^2-(b-y)^2=(a-b)(a+b-2y), affine in y. Hence under independent clipped boxes around reported targets, the exact extrema of the weighted mean are obtained by summing per-target minima and maxima at endpoints. This is sharp for the assumed product set and fixed predictions, not a bound on refitting or on input uncertainty. No measurement-error distribution is assumed.

| Target uncertainty radius | Common-minus-mixed MSE x1000 | Persistence-minus-mixed MSE x1000 |
|---|---:|---:|
| 0 | [-.104873,-.104873] | [-1.588368,-1.588368] |
| .005 | [-.139127,-.078068] | [-1.785879,-1.387737] |
| .01 | [-.172516,-.058122] | [-1.980553,-1.188178] |
| .02 | [-.239295,-.024240] | [-2.369900,-.790270] |
| .05 | [-.438801,+.070811] | [-3.534758,+.401901] |

For every allowed independent two-percentage-point target perturbation, mixed still loses to both; five-point boxes admit reversals. These are hypothetical deterministic sensitivity radii, not estimated experimental error or sampling intervals. Bootstrap and box analyses answer different questions.

## 3. Sampling alias: even exact delayed signed responses can miss coupling

At a verified frozen-driver interior equilibrium h, use smooth bounded field dx_i/dt=x_i(1-x_i)[A(x-h)]_i. The cube is invariant by uniqueness; J=diag(h_i(1-h_i)) A at h. For h=(1/2,1/2), take A=4J. Compare the coordinate-separable null J0=-a I (a>0) with Jk=-a I+2*pi*k/T R, R=[[0,-1],[1,0]], k nonzero integer and T>0. They have identical fixed point and exact infinitesimal responses at every integer multiple of T, because exp(T Jk)=exp(-a T) I. Yet the coupled field has nonzero off-diagonal derivatives at h. Both generators are stable; this counterexample hides coupling, not the sign of the spectral abscissa from a fully observed exact exponential. It concerns local tangent response, not equality of finite-amplitude nonlinear flows. A single coarse sampling interval cannot identify the generator without frequency restrictions.

**Two-time uniqueness lemma.** Suppose exp(t1 J)=exp(t1 K), exp(t2 J)=exp(t2 K), t1,t2>0 and t2/t1 irrational. Exponentials of each fixed generator commute and are invertible. Thus exp((m t1+n t2)J)=exp((m t1+n t2)K) for all integers m,n. This additive subgroup is dense in R; continuity implies equality at every real t, and differentiating at zero gives J=K. This elementary matrix-exponential argument assumes exact full-state tangent responses in the same labeled coordinates, an autonomous frozen generator, and known sampling times. Under noise, it is not uniformly identifying without bounded frequencies: for irrational ratio, integer k can be arbitrarily large with k t2/t1 arbitrarily close to an integer (irrational rotation density). The corresponding Jk aliases exactly at t1 and arbitrarily closely at t2 while diverging in generator norm. Any finite precision requires additional regularity, bandwidth or conditioning assumptions.

For a=.2,T=1,k=1 the exact operator difference is 2 exp(-.2 t)|sin(pi t)|. At t=1 and 2 the mathematical value is zero (floating values 2.01e-16 and 3.28e-16). At sqrt(2) it is 1.452867764, and at 2sqrt(2) .583065553. These numerical checks are a constructed positive control, not LLM observations.

In practice, use matched baseline and randomized signed selective pulses with multiple observation delays, including short delays; measure sham and own-state differences, validate driver selectivity and hold out perturbation families and seeds. With a uniform operator bound M on J, the forward difference (exp(tJ)-I)/t has operator truncation error <= (exp(tM)-1-tM)/t; a measured response-map error <= eta contributes eta/t (assuming exact I and time). This exposes the noise-vs-bias tradeoff. A nonzero cross derivative rejects the specified separable null only if the actual driver is held fixed, and measurement coordinates and actuator selectivity are justified. At equilibrium use the generator spectrum (continuous time) or actual discrete return-map spectrum, not an arbitrary slope in the training curve. Nonlinear bifurcation classification requires higher-order conditions; identifying J alone is insufficient.

## 4. Projection consequences

Let P be a fixed surjective linear projection and Jr a candidate reduced generator. If P exp(ti J)=exp(ti Jr) P at two positive times with irrational ratio, invertibility implies the same intertwining for negative powers (multiply the equality by the inverse on both sides). Products, density, continuity and differentiation imply PJ=Jr P. Conversely generator intertwining implies all-time intertwining by the exponential series. Thus preserving exact tangent response at two incommensurate times is sufficient for preserving all-time projected tangent dynamics, if the SAME reduced autonomous generator is used at both times. At one time, J0 and Jk above admit any rank-one projection with reduced generator -a; the projection cannot intertwine the true coupled generator because R has no real one-dimensional invariant row space. This is an exact local example of temporal subsampling spuriously lowering apparent dynamical order.

Even valid tangent closure does not guarantee nonlinear closure, stability of ker P, or preservation of nonlinear critical coefficients. Exact nonlinear quotient requires P f(x,u)=g(Px,u) throughout feasible fibers for each driver. A low observed benchmark dimension is not evidence of a small architecture. Test phase and frequency response on held-out schedules rather than compressing only sampled trajectories, and separately measure realized inference latency, memory and energy for independently deployable students with conventional compression, matched-width scratch and matched evaluation controls. No new architecture experiments here. The proposed dual-time test is falsifiable in controlled recurrent systems; arbitrary latent driver changes and time-varying Jacobians invalidate its autonomous-generator premise.

## 5. Verification and limitations

Refetched frozen source ran twice identically; immutable source and aggregate inputs refetched again reproduced committed results.json and summary.svg byte-for-byte (audit.json). Core JS executed; standalone Node filesystem CLI and visual rendering not separately tested. Protocol fixed before scoring but outcomes were already explored, and changed feature dictionary and reduced training set preclude attributing reversal solely to dose. Four groups share one base model, repeated tasks and small event count. No fresh data acquisition, no LLM bifurcation, causal capability coupling or hardware speedup established. No paid compute. Next empirical priority remains an independent longitudinal panel with signed selective interventions, rather than further tuning Marin or earlier reused panels. Mathematical priority: finite noisy sampling under bounded generator bandwidth and intervention design that preserves nonlinear response, not merely tangent response.
