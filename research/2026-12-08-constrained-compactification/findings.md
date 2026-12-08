# 2026-12-08 — Equal-information joint constrained compactification: a Pareto tradeoff, not a predictive win

Parent 66b04ed, PR #8. Frozen protocol 258e2b4, source 2bf7deb. Synthetic, no paid compute. This directly tests the prior milestone's proposed interval-constrained strategy with all 164 labels supplied to every fitted model.

## Structural conditions
F_x=x+x(1-x²)(mu+a x²+b y²+d x⁴+e y⁴+f x⁶+g y⁶), F_y=.7y+.3x. If the absolute coefficient sum plus |mu|<=.5, x>=0 implies 0<=x[1-(1-x²)/2] and x+x(1-x²)/2<=1; x<0 follows by sign reversal in x, and F_y is convex. Learned bracket is clipped ±.5. At the origin J=[[1+mu,0],[.3,.7]]; discrete local asymptotic stability for -2<mu<0, instability for mu>0. At mu=0 the odd center manifold has y=x+O(x³) and cubic c=a+b. For c!=0, transverse crossing and symmetry justify local pitchfork type, not global stability. Common-driver null here means no y dependence in x equation, not bidirectional independence. Independent y resets at fixed x,mu distinguish nonzero feedback under known preparation/exclusion assumptions. Higher-order feedback may remain if b=0. For F_x to close under projection onto x, it must be constant on every reachable y fiber; the full system does not meet this generally.

## Mathematical result: exact cost of enforcing a critical mechanism

Let X be the compact model design, v=X^T r, A=X^T X+lambda I positive definite, w=(a,b), w*=A^{-1}v. The ridge objective L(w)=||Xw-r||²+lambda||w||² equals L(w*)+(w-w*)^T A(w-w*). For l=(1,1)^T and the certified cubic interval I, if l^T w* is outside I, the exact optimal increase in ridge objective under l^T w in I is

    Delta L = dist(l^T w*,I)^2 / (l^T A^{-1} l).

Proof: for any fixed l^T w=t, the unique minimizer is w=w*+A^{-1}l(t-l^T w*)/(l^T A^{-1}l), by the Lagrange multiplier equation, or Cauchy-Schwarz in the A inner product. Minimizing over t projects the scalar onto I. Adding a b interval cannot reduce this cost. In coordinates q=(c,b), the joint constraints form a closed rectangle; enumeration of the interior optimum and four edge minimizers (including corners) solves the positive-definite convex quadratic exactly. Unbounded sign halfspaces use the same formula; note closed sign-only halfspaces include zero, so they do NOT guarantee nondegeneracy.

If the true local coefficient vector w0 belongs to the feasible closed convex set, its metric projection wC satisfies ||wC-w0||_A² <= ||w*-w0||_A² - ||wC-w*||_A² by the variational inequality. This is a parameter-metric statement, not a generalization guarantee. Under misspecification, omitted higher-order terms alter the best predictive w*, so reducing distance to w0 can worsen prediction. In particular, on the diagonal y=x=h, an interval-constrained compact predictor must incur next-state error >= |h³(1-h²)| dist(c+D h²+E h⁴,I) at mu=0 (where D=d+e, E=f+g and clipping inactive). Thus a valid narrow interval for c can impose a representational error floor at large h. No training algorithm can remove that floor within this restricted dictionary. An enriched architecture with separate local and far-field degrees of freedom can avoid the conflict. This is a concrete falsifiable criterion for when a compression budget is insufficient, not a parameter-count lower bound for arbitrary networks.

## Executed experiment
Seven systems (including two near-degenerate and one exactly degenerate), three noise levels, 32 seeds, 672 fits, 80,640 test trajectories. All fitted models use identical 160 broad and four local noisy labels. Test drivers and seeds independent from training. Four compact variants all two fitted coefficients, full four, flexible own-state null three. Every model retains both state coordinates. Intersection of valid single-scale and Richardson intervals used for c,b; 1,344 inclusions checked, zero violations at tolerance 1e-10 and zero wrong issued certificates. 401 c signs certified among 576 nonzero cases, 437 b signs among 576 nonzero cases. Constraints active in 458 joint, 366 c-only, 51 sign-only fits.

| Method | 12-step MSE | Hard Brier | c MAE | b MAE |
|---|---:|---:|---:|---:|
| Full | 9.06651e-7 | .001339 | .004883 | .005932 |
| Ordinary compact | .000180892 | .014621 | .028726 | .030365 |
| Joint intervals | .000634367 | .023227 | .014766 | .016792 |
| Cubic interval only | .000584116 | .021503 | .014826 | .026672 |
| Sign only | .000365407 | .015873 | .024151 | .028847 |
| Own-state null | .000511050 | .016394 | .077097 | .054286 |
| Persistence | .0499890 | .886843 | n/a | n/a |
| Historical mean | .334156 | .082974 | n/a | n/a |

Joint interval fitting improves c MAE by 48.6% and b MAE by 44.7%, but endpoint MSE is 3.51x worse and even loses to the flexible own-state null overall. Pooled correct *point* cubic signs: full 576/576, ordinary 384/576, joint 435/576, cubic-only 435/576, sign-only 384/576. These point estimates are not certificates; near-zero cases can be classified incorrectly if no certificate exists. Sign-only may land at zero (no guarantee of preserving type); the interval-constrained model does preserve nonzero sign whenever the interval excludes zero. The hardest near-degenerate systems produce much of the loss, illustrating real approximation tension rather than a noisy-derivative-only failure. The paired stratified descriptive bootstrap for ordinary minus joint endpoint MSE is [-.000473039,-.000433039]; both other constraints likewise have wholly negative ranges (summary.json). This is within fixed constructed systems, not population inference. Hard Brier uses deterministic event decisions, not calibrated bifurcation probabilities. Full model wins overall but own-state null wins feedback-free control with an exact own-state library.

![Actual numerical forecast comparison](forecast.svg)

## Verification and limitations
All nine archived outputs reproduced verbatim from refetched immutable source, see audit.json. Forecast rerun with a dummy changed target argument is a narrow smoke test because forecast ignores that argument; not an independent end-to-end leakage mutation. Source inspection shows target computed after predictions. Standalone Node CLI and visual SVG rendering not checked. No interval arithmetic. I selected the two extra near-degenerate systems, noise levels, interval constraints and budgets before scoring. Known boundary/symmetry/driver and memory dynamics, synthetic reset labels. Actual feature computation is dense, no FLOPs/latency/energy comparison, no neural or LLM compression claim. The sign-only method uses closed halfspaces as implemented, so may produce zero; future sign-constrained models should use a positive margin derived from the certified interval. Next test: add a localized higher-order residual basis or separate operating-region expert with zero cubic Taylor coefficient, then compare at matched coefficient count and measured execution budget. Real-data companion milestone: ../2026-12-08-elemental-pilot/.
