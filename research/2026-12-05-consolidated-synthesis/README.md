# Intelligence Horizon — December 5, 2026 scientific synthesis

## Transfer operators, observational equivalence, nonlinear dynamics and architectural compactification

This retrospective synthesis uses frozen December 5 archives; it introduces no new experiments, model fits or training. PR #8 remains draft. The central result is that observation, identification, prediction and compactification are distinct scientific problems.

## 1. Evidence summary

- **Mathematical demonstrations:** exchange symmetry can hide endogenous coupling from aggregate observations; identical immediate intervention responses can conceal distinct stability regimes; response-preserving rank reduction admits exact kernel and singular-value criteria.
- **Empirical findings:** low-rank predictors sometimes improve on full nonlinear predictors, but persistence wins on Fluid; TaskWeb transfer structure generalizes better across related settings than across entire families.
- **Conjecture:** response-aware architectural compression may preserve useful capabilities at lower realized computational cost. Neither actual LLM criticality nor causal capability coupling nor architecture compression is established by these studies.

## 2. Fluid: regularization is not forecasting skill

The reused Fluid panel contains 2,712 measurements, 452 six-capability vectors, six trajectories and four families. The two protocols share 252 held-out scalar targets (42 nonoverlapping four-checkpoint windows), 31 events defined by absolute score change >= .02. Early training windows come from other families. The second protocol requires three past changes, recomputes PCA and scaling within inner family folds, and selects ridge penalties from .01, .1, 1, 10 and infinity (exact persistence). Rank selection and event residual calibration reuse inner validation observations. The first protocol uses fixed ridge .1 and in-sample residual calibration. PCA rank refers only to projected cross-capability inputs, not total forecasting dimension.

![Fluid protocol comparison](fluid-protocol.svg)

| Model | Fixed MSE x1000 | Nested MSE x1000 | Nested event log loss | Nested Brier |
|---|---:|---:|---:|---:|
| Persistence | .240074 | .240074 | .439236 | .129567 |
| Historical | .327620 | .308114 | .487179 | .152673 |
| Common driver | .393390 | .326895 | .599719 | .190684 |
| Own history | — | .296834 | .553050 | .170672 |
| Additive | .583347 | .296614 | .559922 | .185875 |
| Full nonlinear | .726945 | .339228 | .614856 | .189111 |
| Rank 1 | .416503 | .406408 | .780823 | .228875 |
| Rank 2 | .504523 | .294270 | .525429 | .170046 |
| Rank 3 | .510033 | .289227 | .532934 | .170095 |
| Inner-selected rank | — | .326500 | .599319 | .193910 |

Rank one improves on full nonlinear by 42.71% in the fixed protocol but reverses under nested tuning and changed history. Fixed rank three improves nested full nonlinear by 14.74%, yet has 20.47% greater MSE than persistence. Inner-selected rank improves full nonlinear by only 3.75%; selecting rank three using outer outcomes would be post hoc. Persistence wins all three pooled metrics in the nested protocol. Rank three loses to persistence in each family on point MSE.

![Family-specific errors](fluid-families.svg)

Write the future capability state as x(t+h)=x(t)+Delta and a nonlinear forecast as x(t)+g_hat. The squared-error risk difference is

$$R_g-R_{pers}=E\|\hat g\|^2-2E\langle\Delta,\hat g\rangle.$$

A correction must align sufficiently with the true change to offset its magnitude. Low-rank projection can suppress poorly estimated interactions and variance while still failing this criterion. This is an exact risk identity and a plausible bias–variance interpretation, not an empirical decomposition of the observed errors. Near-persistence behavior, noisy scores and distribution shift are possible explanations, not established causes. Rank one explaining 84.78–88.52% of training-level variance and rank three explaining 98.16–99.46% do not establish predictive or intrinsic dynamical dimension.

## 3. Aggregate observational equivalence

Consider the symmetric bounded map

$$x'=\tanh(ax+by+h),\qquad y'=\tanh(bx+ay+h).$$

Set m=(x+y)/2, q=(x-y)/2, lambda=a+b, d=a-b, T=tanh(lambda m+h), V=tanh(dq). The exact addition identities give

$$M=\frac{T(1-V^2)}{1-T^2V^2},\qquad Q=\frac{V(1-T^2)}{1-T^2V^2}.$$

The closed quotient on (m,w=q^2) depends only on |d|. Swapping a and b, even independently at every step with fixed lambda and shared driver, leaves all mean and squared-transverse trajectories identical by induction. Pure self-coupling (a=lambda,b=0) and pure cross-coupling (a=0,b=lambda) therefore cannot be distinguished by passive means even with arbitrary known shared-driver schedules, perfect observations and diverse initial states. This is structural nonidentifiability in this specific model, not a claim about every network. Label-resolved selective pulses at a diagonal equilibrium yield (1-z^2)(a,b)^T and distinguish the two if drivers and actuator leakage are controlled.

The quotient is not a local dimension reduction in its interior. It loses sign information. At a diagonal equilibrium z the original eigenvalues are L=lambda(1-z^2), r=d(1-z^2); quotient eigenvalues are L,r^2. Thus modulus stability thresholds survive but signed dynamics and relaxation rates do not. For known parameters and T,d nonzero, consecutive means recover w using W=(T-M)/(T(1-MT)), w=atanh(sqrt(W))^2/d^2. At T=0 inversion fails; at d=0 the mean is autonomous. Near synchronization,

$$M=T-T(1-T^2)d^2q^2+O(q^4).$$

![Toy-model observability conditioning](symmetry-conditioning.svg)

The archived saddle (lambda=1.2,d=.2,h=.025,z=-.1285784151) has L=1.1801611, r=+/- .1966935 and quotient r^2=.03868834. A bounded mean error of 1e-5 allows |q| up to .04446488 at that state. This is a deterministic ambiguity interval, not a confidence interval. Seven archived numerical checks confirm exact floating-point aggregate equivalence; analytical identities supply the proof. The example is not measured LLM dynamics.

## 4. Transfer operators: distinguish external response from feedback

For a controlled map F at a verified frozen-input equilibrium, J=D_x F describes endogenous dynamics while B=D_u F describes intervention response. In F_A(x,u)=tanh(Ax+u), choose A0=.8 I and A1 with diagonal .8 and off-diagonal .4. Both satisfy F_A(0,u)=tanh(u) for every u and B=I, yet spectral radii are .8 and 1.2, respectively. The former equilibrium is locally stable and the latter unstable. Immediate intervention response cannot identify endogenous stability.

After a pulse and with subsequent drivers fixed, linearized responses are B, JB, J^2 B, etc. Full state observation and full-row-rank B permit J=(JB)B^+. Otherwise identification is restricted to reachable and observable modes; output Markov parameters CJ^kB identify minimal realizations only up to similarity, not necessarily labeled capability derivatives. A nonzero off-diagonal J rejects the coordinate-separable null locally only with adequate state and driver controls.

A robust discrete stability certificate for stable J_hat and ||J-J_hat||_2 <= epsilon is

$$\epsilon<\min_{|z|=1}\sigma_{min}(zI-\hat J).$$

The singular-value perturbation bound prevents eigenvalues crossing the unit circle along the interpolation from J_hat to J. Nonnormality makes eigenvalue margins alone insufficient. Continuous time instead uses the equilibrium generator and imaginary-axis criterion. None of these LLM datasets supplies a verified equilibrium or calibrated Jacobian error bound.

## 5. TaskWeb: transfer structure is setting-dependent

The independent published panel (Kim et al., EMNLP 2023, https://aclanthology.org/2023.emnlp-main.680/) contains 441 directed task pairs, 22 named tasks, 21 targets, seven settings in three families, and 3,087 setting-pair summaries. PM is the proportion of seeds benefiting from source-then-target training over target-only training; it is neither temporal transition probability nor a dynamical Jacobian. The primary split holds out entire T5, GPT2 or RoBERTa families; secondary holds out individual settings, permitting related T5 variants in training. Rank approximations use zero-filled training residual matrices (structural mask, not observed missing edges); the two-hop correction uses inner-family tuning.

![TaskWeb cross-family versus setting transfer](taskweb-transfer.svg)

| Method | Family PM MSE | Setting PM MSE | Family fractional log loss |
|---|---:|---:|---:|
| No beneficial transfer | .421050 | .421050 | 2.540567 |
| Global history | .122491 | .119016 | .697442 |
| Additive | .145668 | .116638 | .779270 |
| Pair history | .158991 | .114591 | .848523 |
| Rank 1 | .148356 | .113641 | .786823 |
| Rank 2 | .147567 | .112831 | .797512 |
| Rank 3 | .149770 | .112251 | .804118 |
| Two-hop | .158700 | .114302 | .844807 |

Rank three improves setting-holdout MSE by 5.68% versus global history but worsens family-holdout MSE by 22.27%. Two-hop worsens family MSE by 29.56%. Global history also wins under equal family weighting. The top three singular directions capture 66.43%, 64.01%, 52.70% of training residual Frobenius energy in GPT2, RoBERTa and T5 holdouts respectively. These constructed score operators are not calibrated state responses. Only three family groups, related tasks and shared seeds limit inference. No universal coupling operator follows.

## 6. Implications for coupled intelligence

A general conjectural model permits nonlinear cross-capability terms C_ij in x_i'=sigma_i(f_i(x_i,u)+sum_{j!=i} C_ij(x_i,x_j,u)). The separable null sets those terms to zero conditional on complete common drivers. Mathematical examples demonstrate possibility and nonidentifiability, not actual LLM coupling. Failure to beat persistence is evidence against incremental forecasting utility under the tested protocols, not a falsification of causal coupling. Conversely, predictive success would not prove coupling. Sharp score velocity or acceleration alone does not establish a stability transition.

## 7. Architectural compactification

Distinguish observational projection (statistical representation), dynamical reduction (preserving selected evolution/response properties), and actual architecture compression (parameters, FLOPs, memory, latency). Only the first receives limited empirical support in these two studies.

For stacked linearized response operators S=[H_0;...;H_K], a fixed rank-r projection P permits exact decoding S=QP iff ker P is contained in ker S; such a projection exists iff r>=rank S. The best rank-r orthogonal projection satisfies

$$\min_{\Pi_r}\|S(I-\Pi_r)\|_2=\sigma_{r+1}(S).$$

The squared Frobenius error is the squared singular-value tail. For differentiable nonlinear response G on a convex open domain, exact factorization through P holds iff DG(u)v=0 for all u and v in ker P (integrate along fibers). These statements concern selected responses, coordinates, norms and regimes, not neural parameter lower bounds. Dynamical closure additionally requires P F(x,u)=f(Px,u) and preservation of outputs and interventions.

Basin fidelity matters: in the archived cooperative saddle example the local separator is m=phi(q)=z+c q^2+O(q^4), c=z(1-z^2)d^2/(L-r^2). A contracting hidden difference can change the eventual attractor. Preserving mean trajectories or high-variance modes is insufficient to guarantee basin fidelity. This is a local mathematical demonstration, not evidence of LLM reasoning attractors.

A conjectural architectural objective is L_task + alpha L_response + beta L_basin + gamma C_compute. Compare response-aware selection with ordinary pruning/distillation, nested subnetworks, smaller directly trained models and a parent at matched realized inference budget (including verification, retries and routing). Report stored/active parameters, FLOPs, latency, memory, and training/calibration costs separately. Reject the hypothesis if independently held-out response or task performance fails to improve at matched budget. This is a proposed objective and evaluation criterion, not an experiment performed here.

## 8. Limitations and conclusion

Fluid is a repeatedly inspected panel with four heterogeneous family folds; TaskWeb has three. Group-deletion ranges are descriptive, not confidence intervals. Event score changes are not bifurcations; TaskWeb fractional Brier includes within-summary Bernoulli variance. Mathematical derivations specialize established symmetry, control, stable-manifold and singular-value mathematics; not Lean-certified. No raw seed audit, independent refit or new experiments were conducted for this synthesis. Figures use archived aggregate values only. The figure numbering here follows repository file names.

**Proposed research principle:** effective intelligence dimensionality should be defined not exclusively by observable performance, but by the dimension needed to preserve scientifically relevant causal responses, dynamical evolution and accessible outcomes. This remains a hypothesis, not a law.

## Pinned sources

- [December results index](https://github.com/dwtrott/intelligence-horizon/blob/main/results/README.md)
- [Draft PR #8](https://github.com/dwtrott/intelligence-horizon/pull/8)
- [Basin separator findings and archive](https://github.com/dwtrott/intelligence-horizon/tree/84b702aceb03879bf2451b590b9c0968051e77b7/research/2026-12-05-basin-separator)
- [Symmetry and shrinkage findings and archive](https://github.com/dwtrott/intelligence-horizon/tree/ac2665e3490f1562dd350931643b2aca26684a58/research/2026-12-05-symmetry-and-shrinkage)
- [Transfer operator findings and archive](https://github.com/dwtrott/intelligence-horizon/tree/1608513920ecddbc10dd0265296168ba89919f16/research/2026-12-05-transfer-operator)
