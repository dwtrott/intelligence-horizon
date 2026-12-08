# 2026-12-07 — Anchored observability and robust task weighting

Continuation of draft PR #8, inspected parent 0facf577da2ebce2a70c79342b20812f99f40e73 (switching-induced criticality and moving projections). Protocol frozen at aaf75161da21b15d5ee098cc94e91666084e5be2. No paid compute. This milestone adds a constructive response to the KL orientation ambiguity and a retrospective robustness analysis of the existing architecture frontier; it does not refit longitudinal predictors.

## 1. Recover signed task readouts from anchored divergences

For a categorical probability vector p in the interior of the m-simplex, let q_0,...,q_l be fixed, known, strictly positive probability anchors, with common category ordering. Define d_i=KL(p||q_i). The entropy term cancels:
 
d_0-d_i = sum_j p_j log(q_ij/q_0j) = L_i p.

Let U be an m by (m-1) orthonormal basis for the zero-sum tangent space and p_* any known simplex point. Then p=p_*+Ua, and the vector of divergence differences b obeys b-Lp_*=(LU)a. If LU has full column rank, signed p is uniquely recovered by the pseudoinverse, including orientation, with no trajectory smoothness assumption. This is a sufficient and necessary rank condition for recovery from the *differences alone* on the interior: if rank deficient, small opposite displacements in the nullspace give identical differences. It is not a necessity claim for using the undifferenced KL values, which also carry entropy. If each divergence measurement has absolute error <= eta, the error in p is <= 2 sqrt(l) eta / sigma_min(LU); shared anchor error can correlate the rows, and the bound assumes exact anchor probabilities. Simplex projection cannot increase Euclidean error to a true simplex point. Unknown anchor probabilities, category permutations and mean-of-item divergences rather than divergence of the same aggregate distribution need separate treatment.

For Bernoulli p, with distinct anchors q0,q1, let Delta=logit(q1)-logit(q0). Then
p = [d0-d1-log((1-q1)/(1-q0))]/Delta,
and |p_hat-p|<=2 eta/|Delta|. A single neutral anchor q=.5 is invariant to p -> 1-p and cannot disambiguate the +tanh/-tanh systems from seed-divergence. Two known distinct anchors suffice. If the raw oriented probabilities can be stored directly, that is preferable; anchored KL is a fallback when only divergences are available. It cannot retrospectively recover signed probabilities from the existing same-time pairwise KL table alone.

## 2. Coupling and compactification

Use the bounded state map x_(t+1)=tanh(H(x_t,u_t)) with specified task coordinates and fixed exogenous driver sequence. Null H_i=h_i(x_i,u_t); coupled alternative H_i=h_i(x_i,u_t)+sum_j a_ij h_ij(x_i,x_j,u_t) plus mixed higher terms. Boundedness is automatic. For fixed u, a nonzero signed cross-coordinate response rejects the separable null only under selective intervention and exclusion of changes in latent common drivers; arbitrary latent forcing and nonselective interventions remain observationally confounded. The mixed factorial test must be on a predeclared link or state scale. Independent trajectories need conditional excitation, or randomized selective perturbations, and held-out prediction on unseen drivers/seeds.

For task readout p(x), the derivative of the anchored difference readout is L Dp(x). Since each column of Dp has zero sum, full tangent rank of L gives ker(L Dp)=ker(Dp). Thus local information about signed readout derivatives is preserved, not merely their squared magnitudes. With J fixed-driver equilibrium derivative, the stacked delayed anchored observation derivatives have the same kernel as the stack Dp J^t when every anchor readout is injective on the relevant tangent space. Any exact linear quotient preserving all these signed responses must annihilate only directions in that kernel, so rank(P) >= rank of the stack. This is an observable local order constraint, not a network parameter or compute bound. It is necessary, not sufficient, for exact dynamical closure. For nonautonomous drivers replace J^t by the ordered variational product. At equilibrium use the unit circle only for a justified discrete-time map, or the left-half-plane criterion for an autonomous continuous vector field. Recovering signed readouts does not identify hidden modes or imply an empirical stability certificate. For an estimated fixed-driver Jacobian, an operator error smaller than min_|z|=1 sigma_min(zI-J_hat) preserves unstable eigenvalue count by nonsingular homotopy. A true critical point needs nonlinear normal-form and transversality evidence.

Falsifiable experiment: randomize signed task interventions with sham and matched driver exposure; retain oriented task probabilities or fixed-anchor KL at multiple delays. Compare signed-response-preserving reduction to distance-preserving reduction with the same dynamic state budget; score held-out pulse trajectories, response sign and transition type, against common-driver, persistence and historical-mean baselines. For actual architecture compare independently deployable reduced models with conventional and parameter-matched controls, identical prompts/decoding, and measured latency, memory, throughput, energy or FLOPs, with preregistered capability weights and individual task noninferiority constraints. No such architecture experiment was run here.

## 3. Executed anchor experiment

For k=.8,1,1.2 and 61 steps each (183 paired-time records), initialize x=.03, apply F_+=tanh(kx) and F_-=-tanh(kx), and map states to p=(1+x)/2. Neutral-anchor KL difference <=7.633e-17. Fixed anchors .25 and .75 recover both signed trajectories to max error 1.388e-16. Perturb each anchor distance in opposite directions by eta=.0001: maximum reconstruction error 9.10239226628e-5 versus analytical bound 9.10239226627e-5 (floating roundoff). No interval-certified arithmetic. This resolves the constructed ambiguity when the additional observations are actually available; it does not resolve the existing BLiMP pairwise-only archive.

## 4. Exact task-weight sensitivity of the architecture frontier

Input: 288 same-corpus model pairs, 48 model evaluations and 46 tasks, from the immutable budget-frontier results at 80e82bebd7eafc0aaf31043190dcddb9e8d8b28d, Git blob 8919a2bdb08d71c48bebe0d5e23663e9c35d924c. Original study: Gadre et al., ICLR 2025, https://proceedings.iclr.cc/paper_files/paper/2025/hash/a91869936a63d814971b6423990ecf6e-Abstract-Conference.html ; https://github.com/mlfoundations/scaling. No new source evaluation or fit. For differences d_i=score_small_i-score_large_i and uniform weight w0_i=1/n, define worst score difference over probability weights w with TV(w,w0)=||w-w0||_1/2 <= e. For 0<=e<=1-1/n, sort d descending. The exact minimizer transfers e mass to a minimum-d task, removing from highest-d tasks in descending order, at most 1/n per donor. Proof: any feasible change has positive and negative mass equal to m<=e; positive mass contributes at least m min(d), while removing mass from the largest d first maximizes the removed weighted sum (exchange argument). These bounds are simultaneously attainable because the minimum receiver has capacity 1-1/n and the remaining donors have at least that mass. The objective is nonincreasing in e; taking e is optimal (ties allowed). Maximum follows by negating d. These are deterministic identification/sensitivity bounds, not sampling confidence intervals or independent trials.

| Radius | All pairs robust wins | Compute<=1 robust wins | Compute<=1.15 robust wins | All robust losses |
|---|---:|---:|---:|---:|
|0|3|1|3|285|
|.01|2|0|2|283|
|.025|2|0|2|274|
|.05|0|0|0|262|
|.10|0|0|0|177|

Counts for all 288, compute<=1 (276 pairs), compute<=1.15 (285 pairs). Compute is 6ND proxy, not actual measured training or inference costs. With equal lexical family weights (AGI Eval, BIG-bench, other) instead of uniform tasks, 6/288 and 4/276 are positive; this is an alternative estimand, not extra replicates. All three previously positive uniform-weight comparisons:

| Corpus; smaller 154M vs larger 412M | compute ratio | uniform gain pp | worst at TV=.01 pp | tipping TV |
|---|---:|---:|---:|---:|
| C4; multipliers 8 vs 1 |1.115128|+.611565|+.466558|.0459814|
| RefinedWeb; 8 vs 1 |1.115128|+.913508|+.691970|.0433433|
| RefinedWeb; 8 vs 2 |.557564|+.222467|-.037200|.00856741|

The unique smaller-model win with no more estimated total training compute reverses with a redistribution of only about 0.857 percentage points of task weight (largest difference pubmed_qa_labeled, smallest winogender_mc_female). C4's favorable uniform average becomes negative under equal-family weights. The result establishes fragility of the *ranking under task-weight changes*, not that any weight choice is objectively better. Related tasks and reused models preclude independent-trial interpretations. No matched-inference budget measurements; no claim that benchmark manifold dimension equals parameter count. Predeclare deployment task weights or a robustness set, and require worst-case improvement or capability noninferiority before claiming general superiority.

## 5. Reproduction and scope

Numerical and SVG generation repeated exactly; fetched committed run.cjs and input from the pinned revisions and independently executed core functions, reproducing results.json and summary.svg byte-for-byte (see audit). All 288 pairwise bounds, 183 toy records and exact sensitivity summaries archived. Node filesystem wrapper and SVG visual rendering not independently executed/inspected. Protocol choices (anchor positions, noise, task weight radius grid, lexical families from previous study) are exploratory choices, not new confirmatory data. No new longitudinal forecasts, leakage audit or causal interventions; prior holdout evidence unchanged, including the recent switching-criticality crossed-deletion warning that the nonlinear event advantage is not uniform. No paid compute. Next priority: independent signed task checkpoint or intervention archive with prospectively frozen null and coupled prediction tests.
