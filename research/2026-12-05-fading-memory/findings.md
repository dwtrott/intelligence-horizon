# 2026-12-05 — Nonlinear fading memory, criticality lost by truncation, and shared-driver stress test

Parent bf5e43d; protocol 096f6f0. No paid compute. Analytical derivations, not Lean-certified. Reanalysis of published means from Bach et al., ACL Findings 2026, Table 13 (https://aclanthology.org/2026.findings-acl.942/), previously examined. No independent data replication.

## 1. Nonlinear memory, with a closed-loop error guarantee
Consider x_(t+1)=f(x_t,q_t,u_t), q_(t+1)=g(x_t,q_t,u_t) on a bounded invariant product domain, with fixed or known driver u. Suppose f is Lipschitz in x,q with constants a,b and g with constants c,d, all nonnegative and d<1. At t>=L reconstruct q by starting at an admissible reference qbar at t-L and applying g for L updates using the observed x and driver history. For earlier t use the known initial hidden state. If ||q_t-qbar||<=Q, then by repeated contraction ||q_t-qhat_t||<=Q d^L, and one-step teacher-forced output discrepancy <= epsilon=b Q d^L. In the tanh example use qbar=0,Q=1, domain [-1,1]^2, a,b,c,d positive. This is nonlinear, not a linearization.

For an autoregressive reconstruction use its own retained history z. Telescoping the g recursion gives hidden error <= Q d^L + c sum_{j=0}^{L-1} d^j ||x_(t-1-j)-z_(t-1-j)|| (for early times omit first term and use t terms). Thus with E_t=max_{0<=j<=t}||x_j-z_j||, equal starting retained states and equal known drivers, the next retained error is <= k E_t+epsilon, k=a+bc/(1-d). If k<1, induction gives uniform E_t<=epsilon/(1-k), independently of rollout duration. Otherwise the generic finite-horizon bound is epsilon sum_{j=0}^{t-1}max(1,k)^j, which need not be useful. A small forced-prediction error alone does not guarantee small autonomous rollout error. For variable drivers the same holds with uniform Lipschitz constants. Contractivity must be verified; a merely Schur-stable hidden linearization does not guarantee nonlinear global forgetting.

108 simulated configurations (36 per L), 120 updates, x0=.15,q0=.4; all teacher-forced bounds and all 78 applicable uniform rollout bounds passed. Maximum errors across configurations:
| L | forced | autoregressive |
|---:|---:|---:|
|1|.127964|.440649|
|4|.078904|.440566|
|16|.025117|.068853|

Classical fading-memory context: Boyd and Chua 1985, https://web.stanford.edu/~boyd/papers/pdf/fading_volterra.pdf. Our elementary bound specializes nonlinear fading-memory ideas to a retained/hidden feedback model.

## 2. Exact criticality threshold for finite nonlinear memory
For f=tanh(a x+b q), g=tanh(c x+d q), a,b,c>0, 0<d<1, zero is a fixed point of the full bounded map. Its linearization has nonnegative entries; if a<1, the full equilibrium has spectral radius above one precisely when bc>(1-a)(1-d). Reconstruct q using L previous retained states and zero initialization every time. The autonomous reduced system is an augmented delay map (dimension L+1, not one). Its linearization at zero is
x_(t+1)=a x_t+bc sum_{j=0}^{L-1}d^j x_(t-1-j).
The companion matrix is nonnegative, irreducible and primitive (a>0 gives a self-loop), so its spectral radius is the unique positive solution of
s=a+bc sum_{j=0}^{L-1} d^j/s^(j+1).
The right side decreases on s>0 while the left increases. Comparing at s=1 gives exact spectral-side threshold k_L=a+bc(1-d^L)/(1-d)=1. Strict inequalities imply local exponential stability or instability of the nonlinear zero fixed point; equality alone is inconclusive for nonlinear stability. Since k_L increases to k, stable full systems are never falsely unstable under this positive-coefficient truncation, but unstable full systems can appear stable. For k>1, preserving the unstable spectral side requires d^L< (k-1)/(k-a), or L>log((k-1)/(k-a))/log(d). This required memory length diverges as k approaches one from above with fixed d and a. For a=.8,b=.02,c=1,d=.95, full spectral radius=1.035078..., k=1.2. L=13 gives k_L=.994663, falsely stable; L=14 gives 1.004930, correctly unstable. These are exact analytical threshold evaluations, not inferred eigenvalues from empirical data. Negative/signed feedback or nonnormal systems need separate analysis. This preserves only spectral side, not bifurcation type, basin or transient fidelity.

Structural common-driver null at fixed u: f_i depends only on own coordinate and u. Calibrated selective state pulses at fixed u and sham controls can reject it via cross-response; repeated follow-up identifies delayed influence if intervention reachability and observation are adequate. A flexible arbitrary unobserved driver can encode the entire path; no passive score-only regression establishes causality. A stationary equilibrium plus certified opposite spectral sides under a controlled parameter sweep is needed before claiming a critical transition; branch structure or normal-form evidence is separately needed for type.

## 3. Stronger real-data predictive stress test
Reused 15 model-method trajectories, three tasks, two prior checkpoints predicting third. Added four comparators as frozen in protocol, with identical per-task ridge grid and outer holdouts. Shared summaries are contemporaneously available at forecast origin. They are not exogenous drivers, hence are not a causal null. SharedDispersion can represent the sum of pairwise products via sum_(i<j) v_i v_j=(9 mean(v)^2-3 mean(v^2))/2 for three tasks (max numerical residual 5.68e-14), but not necessarily their separate effects. ModelHistory uses model-specific historical mean changes when available, pooled mean otherwise.

Nested held-method MSE pp squared:
| predictor | MSE | log loss | Brier |
|---|---:|---:|---:|
|Persistence|66.165|.49749|.17290|
|Historical|45.845|.48382|.16678|
|Common|36.655|.45256|.15646|
|Additive|38.756|.38901|.12937|
|Nonlinear|22.637|.38752|.12868|
|Shared linear|35.871|.43166|.14671|
|Shared quadratic|34.727|.42918|.14864|
|Shared dispersion|34.793|.42782|.14864|
|Model history|35.454|.44344|.15238|

Nonlinear vs shared quadratic MSE advantage 12.091 pp^2 (34.82%), delete-one-method range [9.417,14.782], fixed-prediction target-only SD/sqrt(3) sensitivity [5.319,18.863]. All five method-group differences positive; a two-sided sign test would have minimum p=.0625 even under independent exchangeable signs, which are not established for overlapping training folds. This is not significance. ModelHistory advantage 12.818, delete range [10.586,16.829], target range [5.460,20.175]. Nested held-model result changes: shared quadratic MSE 63.630 vs historical 65.134 and persistence 66.165, original nonlinear 86.883; shared dispersion MSE 64.895, with best log loss .44677 and Brier .14753 among these models. The small advantage of shared quadratic over history (~2.31%) is exploratory, not a robust independent result; strict Qwen vs Llama family held-out fixed shared models all lose to persistence. ModelHistory defaults to global when identity unseen. No evidence of architecture-universal nonlinear interactions.

Event labels use >=5 pp change, not bifurcations. Under destination-only box, nonlinear log-loss difference versus shared quadratic +.04166, range [-.00609,.05927]; shared dispersion +.04030, range [-.00591,.05792]; model history +.05592, range [-.03651,.09147]. Only shared-linear comparison retains a positive sign in both log loss and Brier across the box. Thus point gains do not certify transition-forecast gains. All 2,700 predictions and penalties and probabilities unchanged after outer destination mutation. Full refitting after input perturbation not performed; no raw seed covariance; inner calibration and hyperparameter selection overlap, no new independent data. Fixed family split not nested due to only two families.

## 4. Architectural inference-budget comparator
Wu et al. https://arxiv.org/abs/2408.00724 report Llemma-7B with tree search outperforming Llemma-34B with majority voting at equal inference FLOPs on MATH; this is evidence for a model-size/inference-strategy tradeoff, not response-preserving compression or smaller superiority over a fully optimized larger model. Busbridge et al. ICML 2025 https://proceedings.mlr.press/v267/busbridge25a.html study distillation allocation and show that teacher/student training budget accounting matters separately. A falsifiable test is compare parent, accuracy-distilled student, response-distilled student (matching signed multi-step capability changes at training-only interventions), and optimized inference allocation for each. Predeclare equal test instances, total FLOPs including routing/verification/repeats, measured latency and memory, and amortized training compute separately. Held-out intervention regimes and independent seeds required. Predict response-preserving students retain spectral side and outperform ordinary students in held-out pulse-response error, with no worse matched-budget task accuracy. Reject if not. No architectural training or actual compression here.

## 5. Verification and limitations
Refetched run.cjs and published input; executed functions in JS runtime and reproduced results.json, forecasts.csv, results.svg byte-for-byte. Refetched audit.cjs and reproduced audit.json byte-for-byte. Standalone Node filesystem wrapper not separately run; SVG not visually inspected. 108 deterministic simulations, 2,700 outer forecasts across five design/mode combinations. Parameter and feature choices selected by us and frozen before execution; previously inspected panel, no independent confirmation. The finite memory certificate is analytical and specialized to positive coefficients. No real Jacobian, LLM bifurcation, endogenous coupling or architectural compression established. Prioritize new controlled longitudinal data or low-cost actual neural intervention experiments over repeated tuning of this small panel.
