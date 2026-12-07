# 2026-12-07 — Recurrent sufficiency, minimal state, and the cost of near-coincident modes

Parent 4c781d8ffbf0f0b9c6f98a0aa159fa3e5526f47d, PR #8. Protocol 2793fdfe1a08fd8fbbc85ed7ff5dc6da3e1cf1f6, source 397f82dd862d5986faee89fc5d4ac17a2b46fafb, both before scoring. No paid compute.

## Bounded nonlinear selective intervention

Extend memory-closure example to x'=tanh((1+mu)x+x^3/3+x*(w1*y1+w2*y2)), yi'=ai*yi+(1-ai)*x^2, |x|<=1, 0<=yi<=1, 0<ai<1. The box is invariant by convexity; for frozen mu the origin is an equilibrium and Jacobian diag(1+mu,a1,a2), hence locally asymptotically stable for -2<mu<0, unstable for mu>0. At mu=0 with both poles strictly less than 1, center manifold yi=x^2+O(x^3) gives effective cubic w1+w2; this is a local, nonuniform conclusion as a pole approaches 1. Under a selective paired hidden-state intervention and identical nonzero clamped x and driver thereafter, the transformed response R_h=delta(atanh(x_next)/x) is sum_i wi*delta_i*ai^h. A coordinate-separable null x'=f(x,u) predicts zero if own state and *all* drivers fixed. The continuous-time null dot x_i=x_i(1-x_i) f_i(x_i,u) and alternative with locally Lipschitz bounded cross terms inside the prefactor preserve [0,1]^d. The cross-response is causal only under intervention selectivity; latent-driver perturbations could otherwise produce the same observations. No empirical Jacobian inferred.

## Exact state rank versus noisy identifiability

For a memory kernel g_h=p*a^h+(1-p)*b^h, p in (0,1), construct the two-by-two Hankel matrix H=[[g0,g1],[g1,g2]]. Direct expansion yields det H=p(1-p)(a-b)^2. More generally the r-by-r Hankel of r distinct real poles with positive weights factors as V diag(w) V^T, V_ij=a_j^i, i=0..r-1; determinant is product(w_j) times product_{i<j}(a_j-a_i)^2. Thus exact rank r. Every linear time-invariant realization g_h=C A^h B with state dimension d factors this Hankel as an observability matrix times a reachability matrix, so d>=r, and a diagonal r-state realization attains it. The same lower bound applies to a differentiable time-invariant nonlinear realization whose impulse-response derivative at a fixed equilibrium equals g, by linearizing the input-to-output response; this is not a global lower bound for arbitrary nonlinear, discontinuous, or time-varying encodings. Use indexing where input is incorporated before reading the state; a separate direct feedthrough requires using the strictly delayed Hankel. For this kernel with 0<a,b<1, the shifted Hankel also has rank two, so allowing direct feedthrough does not evade the bound.

If each of the first three kernel measurements has absolute error <=eta, the induced Hankel perturbation has spectral norm <=2eta (Frobenius bound). Distance in spectral norm from true H to unrestricted rank <=1 matrices is sigma_min(H). Thus a measured matrix with sigma_min>2eta excludes a rank-one explanation. A guarantee *for every* noisy measurement around true H requires sigma_min(H)>4eta, by Weyl's inequality. The output field etaCertificate=sigma/2 is distance-to-rank-one exclusion radius around exact H in entry-error units, NOT the uniform noisy discrimination threshold; the latter sufficient radius is sigma/4. This is a conservative certificate, not a sharp minimax bound for structured Hankel alternatives. For p=.6, poles .7,.97, sigma_min=.0105409 and uniform certificate eta<.00263523. For .95,.97, sigma_min=.0000500571 and eta<.0000125143. The latter is about 211 times more stringent. Exact rank remains two, but finite precision may not certify it. This is an application of standard Ho–Kalman realization and matrix perturbation, not a claim of a new general system-identification theorem.

For comparison a single pole m=p*a+(1-p)*b has g0 and g1 exact; Jensen plus Taylor's theorem gives 0<=g_h-m^h<=p(1-p)*(a-b)^2*h*(h-1)*max(a,b)^(h-2)/2 for h>=2 (first two errors zero). For |input|<=1 the induced finite-history convolution error is no greater than the sum of the kernel errors, bounded by p(1-p)*(a-b)^2/(1-max(a,b))^3. This can be loose near marginal stability. For an FIR retaining L taps, tail l1 norm is p*a^L/(1-a)+(1-p)*b^L/(1-b), an exact worst-case supremum over arbitrarily long bounded inputs of matching sign. The two-state recursive representation instead realizes all taps exactly with two retained scalar states; no claim about transformer parameters follows. A recurrence z_i'=a_i z_i+u is bounded by 1/(1-a_i) from zero for |u|<=1, or can be rescaled to [-1,1]. Two state updates plus weighted readout cost four scalar multiplies and three additions per step, versus L multiplies and L-1 additions plus buffer maintenance for FIR, which retains L-1 past inputs (current input available). FIR2 is cheaper arithmetically and uses one past slot; FIR64 retains 63, not 64, past values. The test compares methods at fixed tap/state budgets, not equal measured compute.

## Executed constructed input study

40 deterministically seeded length-160 input sequences per pole pair, identical sequences across the two pole conditions, 12,800 time samples overall. LCG adjacent seeds are not claimed to yield statistically independent replicates; paired resampling ranges describe variability of these sequences only. No training or held-out fit here: all poles and weights are known, and the exact convolution is the reference. This tests realization error under varied inputs, not learned model superiority. RMSE:
| Method | .7,.97 | .95,.97 |
|---|---:|---:|
| instantaneous | 1.172463 | 2.011490 |
| single mean pole | .672431 | .068449 |
| exact two-state | 3.17e-16 | 4.87e-16 |
| FIR2 | 1.067745 | 1.923157 |
| FIR8 | .763197 | 1.472434 |
| FIR32 | .322892 | .513750 |
| FIR64 | .099730 | .130404 |

In the near-coincident case one recurrent state beats FIR64 despite being inexact. In separated case it is worse than FIR32. Two states match exact convolution to floating-point error on every sequence. The single pole is a fixed moment-matching approximation, not the optimized rank-one alternative. FIR uses oracle kernel taps. No actual timing, sleep cost or architecture training established.

## Real archived Pythia forecast

74 archived checkpoints, 7 sizes, both corpora, 168 held-out predictions, 19 events. Earlier transition destinations strictly before origin for fitting; separate calibration destinations equal origin; both corpora of held size excluded. Train-only standardization; fixed ridge 10. Event predictor uses direct ridge logistic fit plus separately fitted penalized intercept (1), unlike previous residual-only Pythia model. Historical/persistence event baselines retain residual calibration, with prevalence baseline separately. All history ends at origin. EWMA decays .5,.9 per available checkpoint (not per fixed token interval if checkpoints missing), initialized at first observed value. Lag summaries use the two preceding observations (earliest available fallback); current and previous change already in base, so one lag is redundant; own and cross summary features include products with own current state. The comparison is intentionally fixed, not tuned; same nominal feature counts between lag and recurrence but not identical effective degrees of freedom.

| Model | MSE x1000 | Brier | Log loss |
|---|---:|---:|---:|
| Persistence | .184555 | .102820 | .365703 |
| Historical mean | .513265 | .195410 | .593417 |
| Historical drift | .331962 | .125408 | .431949 |
| Common | .242616 | .104641 | .389142 |
| Own lag | .247078 | .104408 | .389346 |
| Own recurrence | .245798 | .104512 | .389647 |
| Cross lag | .236762 | .106189 | .394173 |
| Cross recurrence | .243179 | .105783 | .394247 |
| Prevalence | — | .102820 | .365703 |

Persistence wins both point and event metrics (event tie with prevalence). Cross recurrence has MSE 31.8% higher than persistence, 0.23% higher than common, 1.07% lower than own recurrence. Event log loss 7.8% higher than persistence and 1.31% higher than common. Common-minus-cross-recurrence log loss -0.005105, descriptive paired size bootstrap range [-.009567,-.001151]; own-recurrence-minus-cross-recurrence -0.004600 [-.009273,-.000563]; cross-lag-minus-cross-recurrence -0.0000739 [-.003819,.004585]. Own-recurrence-minus-cross-recurrence MSE 2.618e-6 [-1.742e-6,7.143e-6]. No demonstrated advantage for cross recurrent summaries. No independent replication or causal coupling conclusion; small family, 19 events, shared pretraining, missing early observations and researcher reuse limit inference. Direct logistic training underperforms the earlier residual-based common model on this panel; this is not evidence direct event forecasting universally improves calibration.

![Executed figure](summary.svg)

## Literature and next gate

Ho–Kalman/Hankel rank background: https://proceedings.mlr.press/v120/sun20a/sun20a.pdf and https://arxiv.org/abs/2506.08720 (rank-adaptive noisy identification). Mamba (https://arxiv.org/abs/2312.00752) provides genuine independent empirical evidence that selective recurrent state-space architectures can yield favorable language modeling and throughput; it does not establish our capability coupling or sleep hypothesis. The architectural question is whether learned selective interventions expose a response kernel admitting a compact, stable recurrence, and whether training and deploying that recurrence reduces measured end-to-end cost at matched capability, transition forecasts and evaluation budget. A falsifiable next gate is learn poles from independent randomized excitation (not oracle), compare against flexible FIR/learned common-driver, validate on unseen intervention schedules, and compare wall time, memory and total training cost. Before more LLM forecasts, acquire genuinely independent trajectories or intervention data.

## Verification and deviations

Two executions of the fetched core produce identical JSON and SVG; all 168 held-size destination mutations leave corresponding forecasts unchanged. Synthetic reference exact convolution agrees with recurrence to floating-point precision. All logistic fits converged (script throws otherwise). Source and protocol committed before scoring. The synthetic seed schedule, polynomial features, decay grid, calibration and threshold are investigator decisions. Exact-kernel study uses no learned poles; no LLM causal intervention, empirical bifurcation, architectural reduction or matched hardware budget. Standalone Node wrapper and visual SVG rendering were not separately tested. No paid compute.
