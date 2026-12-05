# 2026-12-05 — Exchange symmetry, exact aggregate ambiguity, and nested shrinkage

Parent 84b702aceb03879bf2451b590b9c0968051e77b7; protocol 815d4a1df1dc9cf9f29fa90906ce41295cfd5387; numerical archive and SVG at ccd89aae606f0fee968f705bf8f792bff8e2d237. No paid compute. Prior panel outcomes were known; no new independent evidence.

## 1. Exact aggregate observational equivalence

Consider x'=tanh(ax+by+h), y'=tanh(bx+ay+h), with real bounded centered states x,y in [-1,1]. Set m=(x+y)/2, q=(x-y)/2, lambda=a+b, d=a-b, T=tanh(lambda*m+h), V=tanh(d*q). The exact addition identities are

M=T(1-V²)/(1-T²V²), Q=V(1-T²)/(1-T²V²).

Denominators are positive for finite parameters. The map on (m,w), w=q², is closed:

W=tanh²(d*sqrt(w)), m'=T(1-W)/(1-T²W), w'=W(1-T²)²/(1-T²W)².

Admissible domain |m|+sqrt(w)<=1 is invariant. This is an exact quotient under exchange of capability labels, not a reduction of local dimension in the interior. It preserves means under all known shared driver sequences h_t, including changes in lambda_t and |d_t|, but not labeled states or selective interventions. The functions in w are analytic near zero by the even power series of tanh².

**Theorem:** at fixed lambda_t,h_t, changing d_t to either sign independently at every step preserves every mean and squared transverse state, from identical initial (m,w). Proof: the quotient update depends only on d_t² and induction applies. In particular a purely separable common-driver null a=lambda,b=0 and a purely cross-coupled alternative a=0,b=lambda produce identical aggregate trajectories for every initial labeled state, not just synchronized starts. These two examples have |d|=lambda and are distinct from the contracting transverse system studied in basin-separator. For a,b>=0 and lambda>=0 both are admissible. Even arbitrarily many independent initial states and known shared driver interventions cannot distinguish the two using only means. This is stronger than prior equivalence restricted to the diagonal, although it applies to this specially symmetric observation and map, not arbitrary networks. The full labeled one-step response to a selective x pulse at diagonal z is (1-z²)*(a,b)^T. For the null the y response is zero; for pure swap it is lambda*(1-z²). A label-resolved pulse, with known driver held fixed, can identify the difference; aggregate pulse response at a diagonal state cannot (for the same initial pulse and thereafter shared drivers). Unknown actuator leakage must be bounded independently as in intervention-fidelity.

## 2. Two mean observations recover squared transverse amplitude, not its sign

For d!=0 and T!=0, solve the first addition identity:

W=(T-M)/(T*(1-M*T)), w=atanh(sqrt(W))²/d².

On admissible exact observations W in [0,1), this is unique. Thus consecutive means at known parameters determine the exchange quotient and allow future mean prediction for known shared drivers. A two-sample delay state (plus known drivers) still uses two real coordinates. At T=0, M=0 independently of w; inversion fails. It also fails for d=0, although then the mean is already exactly autonomous. This is a special nonlinear functional-observability calculation, not a generic Takens embedding or parameter-identification claim. See https://doi.org/10.1093/icesjms/fsz209 for delay reconstruction background.

Near q=0, M=T-T(1-T²)d² q²+O(q⁴). Therefore inversion for |q| is only square-root conditioned at q=0: for fixed nonzero T,d, an absolute mean error eta allows indistinguishable |q| of order sqrt(eta/(|T|(1-T²)d²)). More precisely, if the observed next mean equals T, exact candidate means within eta of T can produce that observation under bounded error. This is a deterministic ambiguity interval, not a confidence interval or a statement about IID noise. At lambda=1.2, h=.025, d=.2 and the middle equilibrium z=-.12857841507132228, exact inversion gives |q|<=.04446487835 for eta=1e-5 (intersect with the physical domain). Unknown m, driver or parameter errors could enlarge the interval.

At a diagonal equilibrium, original eigenvalues are L=lambda*(1-z²), r=d*(1-z²). The quotient derivative is upper triangular [[L,-z*(1-z²)*d²],[0,r²]]. It is not similar to the original derivative: the observation q->q² is singular at q=0. The quotient retains the modulus stability threshold for r but loses its sign and changes the transverse relaxation multiplier. Hence estimating a quotient Jacobian and reading it as a full labeled capability Jacobian is unjustified. At the example saddle L=1.1801611094, r=.1966935182 (or negative with exchanged a,b), r²=.03868834012. Selective calibrated pulses at a verified equilibrium can recover signed responses. Passive mean data do not distinguish these models even without noise; unconstrained latent drivers remain a separate nonidentifiability issue.

Executed seven prescribed q values for 20 updates under varying h. Sign-flip and pure-self versus pure-swap means matched exactly in floating point; max squared-state reconstruction error 5.33e-15. No fitted LLM dynamics, no new universal bifurcation exponents.

## 3. Nested family-held-out forecasting

Authenticated Fluid data archive source blob 3d6283ec9cb5530ecf0a43431b5f8a6ce8ff6478, 2712 benchmark measurements from six trajectories and four families. Reuse the basin-separator outer split (early windows from other families, nonoverlapping four-checkpoint test windows from held-out family). Require three past changes for every method (so training rows differ from previous milestone). Normalized checkpoint rank assumes total scheduled checkpoint count is known. Outer family excluded from fitting, PCA, scaling, penalty choice and residual calibration. Within each outer training set, leave one training family out, fit only early windows of remaining families, select ridge penalty [.01,.1,1,10,infinity] by pooled inner point MSE independently for each task and method. Infinity is exact persistence. PCA basis recomputed within each inner fold; rankSelected chooses rank and penalty jointly. A common-driver history model adds two older own-score changes to the recent own change. Event probabilities use selected hyperparameter's inner held-out residuals, Laplace smoothing and clipping; selection and residual calibration reuse inner validation observations, so not independently nested. Threshold abs(change)>=.02. 252 outer targets and 31 events per method; 2520 individual forecasts.

| Method | MSE x1000 | Event log loss | Brier |
|---|---:|---:|---:|
| Persistence | .240074 | .439236 | .129567 |
| Historical | .308114 | .487179 | .152673 |
| Common driver | .326895 | .599719 | .190684 |
| Own history | .296834 | .553050 | .170672 |
| Additive | .296614 | .559922 | .185875 |
| Full nonlinear | .339228 | .614856 | .189111 |
| Rank 1 nonlinear | .406408 | .780823 | .228875 |
| Rank 2 nonlinear | .294270 | .525429 | .170046 |
| Rank 3 nonlinear | .289227 | .532934 | .170095 |
| Inner-selected rank | .326500 | .599319 | .193910 |

Persistence wins all three aggregate metrics. Relative to full nonlinear, fixed rank 3 reduces point MSE 14.74%, and delete-one-family improvement range (MSE x1000) [.025988,.068360]. It also beats common driver on all three metrics under every family deletion, but does not reliably beat own-history or additive (point MSE improvement ranges [-.011711,.042463] and [-.002736,.013998]). Rank 3 loses to persistence in each family; delete-one MSE disadvantage persists. Rank 1 is now worse than full nonlinear (prior fixed-penalty rank1 result did not survive this changed training window and tuning protocol). Inner-selected rank chooses rank1/2/3 in 11/8/5 task-family configurations, and infinity in 4/24. Full nonlinear selects infinity in 8/24, common and own-history in 6/24, additive in 7/24. RankSelected reduces full nonlinear MSE by only 3.75%, delete-one range [-.022719,.025269] x1000; loses to persistence, own-history and additive in aggregate point MSE. Full nonlinear loses to additive on point MSE in every family deletion. Fixed rank 3 is the best learned point model descriptively, but choosing it post hoc using the outer scores is not a valid selection procedure. This does not support robust interaction effects or transition forecasting gains; events are score changes, not bifurcations. Group deletion ranges are descriptive, not CIs; only four heterogeneous groups, correlated tasks and repeated panel inspection. No empirical Jacobian/stability estimate is justified from these forecasts.

Verification: ran the complete numerical computation and SVG generation in JS; repeated each entire outer fold after mutating its separate destination vectors before fitting, identical selections and 2520 predictions/probabilities. This is a window-record mutation, not raw-data preprocessing/refit audit. Refetched committed numerical archive, checked 252 distinct matched targets per method and independently recomputed all 30 aggregate metrics exactly; also refetched code and SVG. Did not independently run the refetched code or standalone Node filesystem wrapper; SVG not visually inspected. No paid compute.

## 4. Architectural compactification and falsification

MatFormer (NeurIPS 2024), https://proceedings.neurips.cc/paper_files/paper/2024/hash/fe066022bab2a6c6a3c57032a1623c70-Abstract-Conference.html , offers nested FFN widths and reports extracted 582M–850M models outperform independently trained corresponding sizes in validation loss and one-shot downstream evaluations. This is an actual architecture-level comparator, not evidence of our dynamical quotient or superiority over its own largest parent at matched total inference budget. A nested model offers a direct test of whether discarding transverse-response information harms novel interventions, even if shared aggregate outputs agree.

Proposed experiment: compare nested submodels selected by held-out task accuracy at fixed FLOP budget against submodels selected by corrected signed response errors (including antisymmetric pulses) and branch fidelity, with independent calibration doses, seeds, and held-out intervention schedules. Include directly trained smaller baseline, ordinary compression, parent at matched total inference compute (including verification/routing/retries), equal evaluation items/decoding; report parameter counts, activated parameters, memory, latency, and training/calibration costs separately. Prediction: response-preserving selection improves label-resolved transfer relative to accuracy-only selection; reject if no reproducible advantage at matched budget. Exact aggregate equivalence in the toy model illustrates why matching means is insufficient. No architecture experiment performed, and no parameter/compute lower bound follows from the quotient.

## 5. Decision and blockers

The previously reported compactification advantage was partly specification-dependent; nested selection narrows it and persistence remains dominant. Focus next empirical acquisition on independent calibrated interventions or genuinely fresh replicated datasets rather than retuning this repeatedly inspected panel. PolyPythias published 50 runs across sizes and seeds (https://proceedings.iclr.cc/paper_files/paper/2025/hash/d611d06e3207330555fbc10810e70163-Abstract-Conference.html); DataDecide offers controlled corpora and three seeds (https://arxiv.org/abs/2504.11393). Neither random seed nor corpus variation is a guaranteed selective capability intervention. No new raw dataset acquired here. The mathematical result is analytical, not Lean-certified, and specializes known exchange-symmetry/observability mathematics. Synthetic parameters, rank/penalty grid and history length were investigator choices. No causal capability coupling, real LLM bifurcation, or architecture compression demonstrated.
