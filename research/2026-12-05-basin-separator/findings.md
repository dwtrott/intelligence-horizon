# 2026-12-05 — Local basin separator and held-out observable compactification

Parent 69c6bdc57f8ae3e28267d3fe2384c7866feebffd; protocol 907576033b2f7ce2507cc8443cb7b55706bb2eba; code and outputs verified at 5f28dbd97c6e2bf2cd5852a7339081eecd0dbf32. No paid compute.

## 1. The local basin boundary is not the one-step sufficient boundary

In the prior bounded cooperative map x'=tanh(ax+by+h), y'=tanh(bx+ay+h), set m=(x+y)/2, q=(x-y)/2, lambda=a+b>1, 0<|d|=|a-b|<1, and 0<h<h_c(lambda). Assume a,b>=0. Write M,Q for the induced map on m,q and z for the unstable middle root of f(m)=tanh(lambda*m+h). Its eigenvalues are L=lambda*(1-z²)>1 and r=d*(1-z²), |r|<1. The map is smooth and locally invertible (d nonzero), so the local stable manifold theorem gives a smooth graph m=phi(q) with phi(0)=z, phi'(0)=0. Symmetry under q->-q and uniqueness of the local stable manifold imply phi even. Write phi(q)=z+c*q²+O(q⁴).

At the saddle, using the addition formula from basin-fidelity,
M(z+delta,q)=z+L*delta-z*(1-z²)*d²*q²+O(delta²+|delta|q²+q⁴);
Q(z+delta,q)=r*q+O(|delta*q|+|q|³).
Invariance M(phi(q),q)=phi(Q(phi(q),q)) yields L*c-z*(1-z²)*d²=c*r². Thus

c=z*(1-z²)*d²/(L-r²).

This coefficient is negative. The prior one-step sufficient crossing boundary has coefficient c1=z*d²/lambda, not c. The exact local basin displacement is larger by |c/c1|=L/(L-r²)>1 to leading order. This is a local expansion, not a global graph claim.

To justify the basin interpretation, let e=m-phi(q). By invariance e'=0 at e=0; its derivative in m at the saddle is L>1. On a sufficiently small rectangle about the saddle the derivative remains >1, so nonzero e grows in absolute value with invariant sign until the orbit exits in m. Choose initial q small relative to the m exit margin; |Q|<=|d|*|q| keeps q small, and the even graph differs from z by O(q²). Positive exit then has both x,y>z, negative exit both x,y<z. The original map is monotone componentwise (a,b>=0); squeeze between diagonal trajectories initiated at min(x,y) and max(x,y), which converge to the same outer fixed point on each side of z. The stable graph therefore separates the two local basins. This uses a verified hyperbolic saddle, not a Jacobian fitted along a training trajectory.

A basin-aware scalar initialization is e0=m-z-c*q² rather than m-z. It predicts the correct side locally whenever |e0|>C*q⁴ for some sufficiently local remainder bound C; for a numerical certificate C must be explicitly bounded, and measurement uncertainties added. The exact coordinate m-phi(q) preserves local branch labels, not full future trajectories, pulse responses, timing or arbitrary interventions; computing it still requires q (or an independently identified proxy). No reduction in network parameters follows.

Common-driver null x'=tanh(lambda*x+h), y'=tanh(lambda*y+h) agrees exactly on the synchronized diagonal for arbitrary shared h histories. The transverse multiplier and cross-pulse derivative differ; the coupled model has d*(1-z²) transverse multiplier and cross response b*(1-z²), whereas this null has lambda*(1-z²) transverse multiplier and zero cross response. A selective pulse comparison requires independently replicated starts at matched frozen driver, calibrated achieved state displacements and independent measurement/actuator error bounds. A coordinate-separable null with arbitrary hidden shared drivers is not identified by these formulas. A nonlinear signature is the quadratic separator displacement; test across independently held-out doses and seeds, with branch occupancy and early cross-response as separate outcomes. Estimate stability only from a local identified map at an equilibrium and propagate derivative uncertainty.

## 2. Executed numerical check

lambda=1.2,d=.2,h=.025, z=-.12857841507132228, L=1.180161109413296, r=.19669351823554937. c=-.004431212291659945, c1=-.004285947169044077. The local basin width is asymptotically 3.3893% larger than the one-step sufficient width. A 300-step bisection of final mean minus z, with seven prescribed q magnitudes, yields:

| q | Numerical width | One-step width | Width / local quadratic prediction |
|---:|---:|---:|---:|
| .01 | 4.4312178943e-7 | 4.2859526000e-7 | 1.0000012644 |
| .1 | .00004431772523 | .00004286490302 | 1.0001264285 |
| .4 | .00071042873844 | .00068714256888 | 1.0020236728 |
| .8 | .00285896148379 | .00276529304897 | 1.0081050115 |

The invariance residual of the truncated graph scales approximately as q⁴: 6.60e-13 at .01, 6.60e-9 at .1. Numerical branch bisection is finite-horizon and finite-precision, not a proof of a global separator. The analytical argument is local and does not infer actual LLM basins.

## 3. Empirical reduction of cross-capability inputs

Previously examined Fluid Language Model Benchmarking archived input, normalized blob 8269d8eb257feade7d6d7e441c91e5b10ae7cf4c, upstream source blob 3d6283ec9cb5530ecf0a43431b5f8a6ce8ff6478. 2712 measurements, 452 complete six-capability vectors, six trajectories, four held-out model families. Split at ceil(.6*(N-1)) checkpoint index (rounding up by at most one); fit on other-family windows ending at or before cutoff and test nonoverlapping four-step windows starting at cutoff. Test 42 windows, 252 scalar targets per method, 31 absolute changes >=.02 (tolerance 1e-12). No intermediate checkpoint used after origin. Fit PCA only to training origin levels and project both levels and previous changes using the training basis; own-score and own-velocity features and normalized checkpoint rank retained in all learned models. PCA rank is NOT total forecasting state dimension. Full nonlinear uses all products including squares; fixed ridge .1 on mean loss, intercept unpenalized, train-only feature scaling, clipped predictions. Training origin rows 207,224,149,161 across respective Amber/K2/OLMo/Pythia folds. Event probability uses in-sample residual distribution, clipping simulated destination scores and Laplace smoothing; this is not independent calibration. Historical and persistence event forecasts coincide (residual shifts cancel in this data). Different split and probability procedure from earlier milestones, so event counts and scores are not directly comparable.

| Method | MSE x1000 | Event log loss | Brier |
|---|---:|---:|---:|
| Persistence | .240074 | .447248 | .132825 |
| Historical | .327620 | .447248 | .132825 |
| Common driver | .393390 | .581540 | .190566 |
| Additive full | .583347 | .716201 | .221509 |
| Nonlinear full | .726945 | .712245 | .221651 |
| Rank 1 projected nonlinear | .416503 | .659645 | .199441 |
| Rank 2 projected nonlinear | .504523 | .674330 | .201036 |
| Rank 3 projected nonlinear | .510033 | .682402 | .202748 |

First PCA component captures 84.78–88.52% of training level variance; first three capture 98.16–99.46%. Rank 1 reduces aggregate MSE by 42.71% relative to full nonlinear; delete-one-family difference (full minus rank1) is [.000036867,.000528670]. Rank1 log loss also improves, range [.01757455,.09022015]. Yet rank1 MSE is 1.735 times persistence, and its aggregate MSE and log loss are worse than common driver. The negative comparison with persistence survives every family deletion for all projected models and full nonlinear. Rank1 vs common driver MSE advantage -.000023112, delete-one range [-.000092159,.000010108]; no reliable incremental advantage. Rank1 loses to persistence point MSE in every family, but improves full nonlinear in three of four. Three components explaining almost all variance do not guarantee predictive superiority. Descriptive group deletion sensitivity, not confidence intervals. The four family groups are heterogeneous, not independent experimental seeds. This analysis uses known outcomes from a previously inspected dataset, so is exploratory despite foldwise outcome separation.

All 2016 forecasts archived. Mutate held-out destination vectors at forecast application (not raw input refit); no predictions change. PCA orthogonality and nonnegative eigenvalues checked in all folds. Independent re-fetch of code, input and outputs at pinned commit reproduced JSON and SVG byte-for-byte. The Node filesystem wrapper was not executed separately; figure was generated but not independently visually inspected.

## 4. Architectural research

Established work on nonlinear balanced truncation with multiple attractors: https://link.springer.com/article/10.1007/s00422-021-00888-4 . Classical linear balanced truncation guarantees do not automatically preserve nonlinear basin structure. The specific local curvature coefficient above is a specialization of stable-manifold theory.

Muralidharan et al., Compact Language Models via Pruning and Knowledge Distillation (NeurIPS 2024), https://proceedings.neurips.cc/paper_files/paper/2024/hash/4822991365c962105b1b95b1107d30e5-Abstract-Conference.html , report pruning/distillation of Nemotron models by factors of 2–4 and compare to similarly sized alternatives. ZipLM (NeurIPS 2023), https://proceedings.neurips.cc/paper_files/paper/2023/hash/ced46a50befedcb884ccf0cbe8c3ad23-Abstract-Conference.html , targets measured inference runtime. Neither proves that training-time capability basin structure is preserved. Compare conventional pruning/distillation, a response-preserving objective, and a branch-aware response objective at matched total inference FLOPs/latency/decoding/verification and evaluation items, account for training and calibration budgets separately. Test branch occupancy and cross-pulse responses under independently held-out selective interventions and ordinary evaluation performance. Hypothesis: branch-aware selection reduces worst-case near-boundary errors at equivalent inference budget; reject if it does not beat conventional selection on prespecified paired held-out tests. Parameter counts are separate. No neural architecture experiment or compute reduction executed.

## Limitations and decisions

I selected the local saddle example, numerical grid, fixed rank and ridge comparisons, event threshold, clipping/residual calibration and holdout rounding. Analytical proofs are not Lean-certified. Prior data reuse, no calibrated selective replicated interventions, nonuniform checkpoint spacing and related model families limit inference. No real causal coupling, LLM bifurcation, or architectural compression established. The current result supports investigating compactified observable models as regularizers, not as compressed intelligence architectures.
