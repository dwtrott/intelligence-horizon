# 2026-12-08 — Noisy nonlinear memory order and controlled pole merging

Continues unknown-memory at c9052f3cce3f551d0d3938f68c3e719f34e31ddf (PR #8, 594 commits when inspected). Protocol 30fa0d8feadbc29672a525780bd7617496528bc4, numerical source b444cc00eb4bdacf20d2d8898fd61476ececeb6a before scoring. No paid compute.

## 1. Model, identification and stability
Use x'=x+x(1-x²)(mu+a x²+sum b_j y_j), y_j'=rho_j y_j+(1-rho_j)x². For 0<rho_j<1 and |mu|+|a|+sum|b_j|<=.5, the box [-1,1] x [0,1]^m is invariant: x'=x times a nonnegative factor and |x'|<=r+.5r(1-r²)<=1 for r=|x|; each memory update is a convex combination. The origin is a frozen-input equilibrium, Jacobian diag(1+mu,rho_1,...,rho_m). At mu=0 a simple +1 multiplier crosses transversally; center manifold y_j=x²+O(x³) gives cubic c=a+sum b_j. With the stated odd symmetry and c nonzero the local pitchfork is supercritical if c<0 and subcritical if c>0; c=0 requires higher terms. All current cases have c>0. No stability classification along a nonautonomous LLM training curve.

The full separable null at fixed common driver is x_i'=f_i(x_i,u), or continuous dx_i/dt=x_i(1-x_i)f_i(x_i,u) on [0,1]^n for bounded locally Lipschitz coefficients. The coupled alternative allows other coordinates and products. In this example b=0 removes hidden-to-visible feedback only, not visible-to-hidden driving. Match own initial state, driver trajectory and other confounders, and randomize selective signed hidden-state interventions versus sham across independent runs; under the separable null the retained coordinate is unaffected. For a nonzero x the prospective one-step difference is x(1-x²) sum b_j delta y_j. At x=0 it vanishes; finite-amplitude/factorial pulses and delayed observations matter. A nonzero effect can reject the specified null only if interventions do not also change unmeasured common drivers. Neither benchmark acceleration nor predictability establishes coupling. Use ordered variational products away from equilibria.

## 2. Noisy Hankel lower bound
At mu=0 and y_0=0, x_0=delta, fixed finite t, x_t=delta+q_t delta³+O(delta⁵), q_t=ct-sum b_j S_t(rho_j), S_t(r)=sum_(l=0)^(t-1) r^l. For stride k,
d_i=q_((i+2)k)-2q_((i+1)k)+q_(ik)=sum b_j (1-rho_j^k)^2/(1-rho_j) (rho_j^k)^i.
For distinct active poles the 2x2 H=(d_(i+j))_(i,j=0,1) has rank 2 for exactly two poles, by the Vandermonde factorization; rank one or zero for one or zero poles. Any fixed linear realization of this sequence has dimension at least rank H. For larger unknown orders a 2x2 rank test is only a lower bound; signed residues can cancel. No statement about arbitrary nonlinear realizations or neural parameters.

Measured cubic coefficients v_t with errors <=e_t produce Hankel error bounded entrywise by M_ij=e_((i+j)k)+2e_((i+j+1)k)+e_((i+j+2)k). For arbitrary unit vectors u,v, |u^T E v|<=|u|^T M |v|<=||M||_2, hence ||E||_2<=||M||_2. Singular value perturbation certifies at least as many true singular values as measured ones strictly exceeding ||M||_2. Take maximum across strides, no probabilistic multiple-testing interpretation. q0 is exact zero. Remainder bound follows prior uniform recurrences: |x|<=X, |y_j|<=Y, |x-delta|<=U, |y_j-delta²(1-rho_j^t)|<=V, |x-delta-q_t delta³|<=W. Start X=delta, Y=U=V=W=0. Set g=X(.08 X²+.24Y), X'=min(1,X+g), Y'=max(Y,X²), U'=U+g, V'=max(V,U(X+delta)), W'=W+.08 U(X²+X delta+delta²)+.24(UY+delta V)+.08 X^5+.24 X³Y. This is valid for |a|<=.08, sum|b|<=.24 at mu=0, by expansion and triangle inequality. Signed pair noise <=eta gives e_t=(W_t+eta)/delta³. Oracle uses exact q_t plus same signed measurement noise divided by delta³, e_t=eta/delta³. Naive uses singular value threshold 1e-8 without any noise guard. All numerical arithmetic floating point.

## 3. Executed results
Six cases x four amplitudes x three noise levels x 32 seeded trials = 2304 trials, 36,864 scalar response measurements at eight delays. Three strides per trial; no false certified lower bounds or numerical bound violations (tolerances in source). Exact rank achieved for one-pole case in 224/384 trials by max over strides. For two-pole cases:

| Case | Finite-amplitude rank-2 certificate /384 | Exact-cubic oracle /384 |
|---|---:|---:|
| Same sign, .3/.9 | 64 |192|
| Same sign, .7/.72 |0|33|
| Opposite signs, .3/.9 |64|200|
| Opposite signs, .7/.72 |0|135|
| Total /1536 |128|560|

Finite amplitude coverage 8.33%, oracle 36.46%; no rank-2 finite-amplitude certificate for either close-pole case, nor at eta>=1e-7. At eta=1e-9, pooled two-pole cases at delta .01,.02,.04,.08 yield 64,64,0,0 out of 128 respectively. Larger pulses can hurt because of the uniform remainder. Naive threshold overstates rank in all 2304 stride checks on the zero/one-pole cases (768 trials x 3). Abstention is not evidence of low order, and true order zero cannot be certified by a lower bound. These are deterministic constructed cases with uniform pseudorandom noise, not population confidence intervals.

![Executed rank certificate](summary.svg)

## 4. Merge close modes with an explicit error tolerance
Let a cluster have weights b_j, poles rho_j in (0,1), B=sum b_j. Replace the cluster by one pole r with weight B, retain a. This preserves the effective cubic c exactly. Let R=max(r,rho_j), M1=sum b_j(rho_j-r), M2=sum |b_j|(rho_j-r)^2. Taylor around r yields
|q_t-qhat_t|<= |M1| S_t'(r)+.5 M2 sum_(l=2)^(t-1) l(l-1)R^(l-2).
The bound uses nonnegative polynomial second derivatives on the pole interval. For same-sign nonzero weights choose r=sum b_j rho_j/B, which lies in the convex hull and makes M1=0; the error is second order in pole spread. With mixed signs this mean may lie outside [0,1] or B may vanish. A midpoint then provides a valid bound but generally retains first-order error. At B=0 the merger is just deletion and can erase a substantial transient despite exactly preserving c. Uniform in t, S_t'(r)<=1/(1-r)^2 and sum l(l-1) R^(l-2)<=2/(1-R)^3. Long-lived poles can thus make the uniform bound very conservative. This specializes Taylor approximation, not a general new reduction theorem.

For fixed finite horizon and same initial pulse, actual full-minus-merged observable error <= delta³ times the cubic bound + W_full,t + W_merged,t, provided each remainder is independently justified (the uniform recurrence above suffices through the evaluated 16 steps here; merger reduces total absolute weight). This is a local conditional bound, not exact nonlinear closure or a global trajectory certificate. For exact linear projection of the full Markov state, unequal hidden poles with nonzero weights generally violate closure: at fixed x nonzero, two interior hidden vectors on the same weighted-sum fiber have different weighted sums after one update unless the weight row is a left eigenvector of the diagonal pole matrix. Center-manifold cubic preservation does not resolve this.

| Pair | Merged pole | Actual absolute q error at t=64 | Taylor upper bound | Memoryless c*t error |
|---|---:|---:|---:|---:|
| Same sign, separated |.54|.535703|16.607677|.970485|
| Same sign, close |.708|.000782779|.000874635|.685714|
| Signed, separated |.60|1.027157|21.209596|1.027157|
| Signed, close |.71|.0285714|.0296307|.0285714|

All 256 computed cubic bound checks passed. The close same-sign merger lowers endpoint cubic error ~876-fold relative to memoryless. Opposite equal weights cancel exactly in the merged model; the separated example has a large missed transient. The far same-sign bound is too loose to justify useful compression at tight tolerance. These q values are cubic coefficients, not actual score units or long-horizon nonlinear errors.

![Executed pole-merger errors](merging.svg)

## 5. Empirical status and falsifiable next step
Independent GLUE held-corpus findings remain unchanged: nonlinear .000611795, common .000487541, persistence .000345101 MSE; historical drift wins event scores. No further tuning on already scored holdouts. New acquisition lead: Liu et al., What do Language Models Learn and When? The Implicit Curriculum Hypothesis (https://arxiv.org/abs/2604.08510) reports a compositional order of capability emergence and function-vector-based trajectory predictions. The reviewed data card https://huggingface.co/datasets/elemental-tasks/paper-artifacts lists 38,889 observed accuracy measurements across ten models, and a 0.40 MB trajectory ZIP https://huggingface.co/datasets/elemental-tasks/paper-artifacts/blob/main/DOWNLOADS.md; the earlier four-model research upload has a visible numerical preview but is not the reviewed release. Attempted direct archive download failed DNS resolution. No complete reviewed panel verified or scored. Shared tasks, models and corpora mean it is not automatically independent of our Pythia results. Before scoring audit actual model/corpus/seed coverage, split entire families and chronological origins, fit flexible common-driver plus own-history and cross-feature models with training-only tuning, compare persistence and historical drift, estimate uncertainty by independent lineage, and use predeclared event threshold and proper scores. No causal claim from prerequisite correlations alone.

Architecture test: learn poles from training-only signed pulse sequences; compare same-budget conventional pruning, scratch and ordinary response distillation with a merger that preserves effective cubic and minimizes the certified transient bound. Hold out pulse directions, amplitudes, schedules and tasks; require clean task noninferiority and held-out response/event fidelity under measured latency/energy/memory and matched evaluation. Include fitting, calibration, decoding and state reconstruction costs. A fixed recurrence with two memory slots vs one is a toy state/operation saving, not a measured LLM parameter or inference gain. No actual neural architecture trained this milestone.

## 6. Reproduction
Refetched committed run.cjs executed twice identically, nine archived outputs (summary JSON, two SVGs and six trial JSONs) refetched from 062d41b4d34bda40d87131e9409142875672ab53 and matched byte-for-byte; audit d3b1cf0c2f373aa6fdb776e2e79b917c2f2d7304. The filesystem wrapper was changed after scoring solely to partition data. Run node run.cjs in this directory; standalone Node filesystem execution and SVG visual rendering not separately tested. Researcher chose cases, noise levels, amplitudes, strides and merger rule before scoring. Only two poles, all c positive, known coefficient bounds, exact prepared equilibrium and symmetry, no interval arithmetic. No new empirical LLM bifurcation, causal coupling or architecture superiority established.