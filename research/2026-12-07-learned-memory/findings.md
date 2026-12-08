# 2026-12-07 — Learned recurrent sufficiency and conditional excitation

Parent c158b1bd3181de50fef4feae1ef39ad097d45c82 (draft PR #8); protocol 4eeb310787fe4a05d00efbcacdf2ccfea55fa69b, real source 246ba84be06860d23a399f0e40361224052393ef, synthetic source 2356ed84aeb9e5009a5993d45dfb1a474d21cfe3, all before scoring. Results d11a551b5648b12c85166a2f96eb15e9966e4e31; repeat audit ef846df1940dd68f53f89542c8c9427e690369cb. No paid compute.

## 1. Distinguishing a common driver from coupled capability dynamics

A bounded continuous-time null is dx_i/dt=x_i(1-x_i) f_i(x_i,u), with coupled alternative replacing f_i by f_i+sum_{j!=i} g_ij(x_i,x_j,u). On [0,1]^d, assume locally Lipschitz fields with bounded coefficients on the box and admissible driver, giving uniqueness and inward/tangent boundary conditions. Under matched initial own state and identical full driver trajectory, a selective perturbation of another coordinate does not change the null's own-state trajectory. It may change the alternative's trajectory; nonzero finite-amplitude contrasts at nonzero states are necessary to reveal interactions invisible to a Jacobian at a symmetric equilibrium. Selectivity and control of hidden drivers must be established, not assumed from benchmark trajectories.

In the previous bounded tanh example x'=tanh((1+mu)x+x^3/3+x(w1*y1+w2*y2)), yi'=ai*yi+(1-ai)*x^2, the box [-1,1]x[0,1]^2 is invariant, and the frozen origin Jacobian is diag(1+mu,a,b). For 0<a,b<1, -2<mu<0 gives local asymptotic stability; mu>0 makes the origin unstable. At mu=0, a local center manifold gives cubic w1+w2 (nonzero required for generic pitchfork, with the usual symmetry and transversality); not uniform as either pole approaches one. Selective hidden-state perturbations at identically clamped nonzero x give transformed response differences proportional to a^h and b^h. This is a constructed model, not a fitted or empirical LLM Jacobian. The current synthetic experiment isolates its linear memory filter, not the full nonlinear feedback loop; its threshold events are not bifurcations.

## 2. Conditional excitation controls practical recovery

For normalized recurrent coordinates z_a(t+1)=a z_a(t)+(1-a)u_t and z_b analogously, 0<a,b<1, |u|<=1, the box [-1,1]^2 is invariant. Under a fixed constant u, the equilibrium is (u,u), and the linear Jacobian diag(a,b) is strictly stable. For independent zero-mean inputs with variance v>0 and stationary initialization, use the geometric sum of independent past inputs:
Q_aa=v(1-a)/(1+a), Q_bb=v(1-b)/(1+b), Q_ab=v(1-a)(1-b)/(1-ab).
Then
det Q = v^2(1-a)(1-b)(a-b)^2 / [(1+a)(1+b)(1-ab)^2].
Indeed, after taking the common denominator the numerator difference is (1-ab)^2-(1-a^2)(1-b^2)=(a-b)^2. Q is positive definite for distinct poles; lambda_min(Q)>=det(Q)/tr(Q). For iid uniform [-1,1], v=1/3:

| Poles | det Q | lambda_min(Q) | condition number |
|---|---:|---:|---:|
| .7,.97 | .000211253 | .00349743 | 17.27 |
| .95,.97 | .00000281623 | .000209960 | 63.88 |

Thus even if the correct filters are supplied, distinguishing their readout weights is about 16.7 times worse in minimum covariance eigenvalue in this example. This is a stationary population calculation, not an estimate from the simulated reset sequences. A constant input at steady state has z_a=z_b, so its uncentered design has rank at most one, and with an intercept both columns have zero centered variation. More observations under that driver alone cannot solve the identification problem.

For finite observed feature matrix Z and nuisance matrix N (intercept or measured common driver), M=I-N N^dagger. In y=N alpha+Z w+e with Euclidean error <=eta, projected least squares gives ||w_hat-P_row(MZ)w||<=eta/sigma_min^+(MZ). If MZ is full column rank, all w are identified noiselessly. If comparing fixed w with null and both allow bounded error eta, uniform discrimination holds iff ||MZw||>2eta. These are standard linear algebra results applied to conditional recurrent excitation; unknown poles add a nonlinear identification problem. A suitable intervention design must separate the driver and the internal modes, e.g. independent selective perturbations and multiple pulse durations. A learned surrogate that fits iid input but fails on persistent blocks does not preserve slow dynamics. No claim of novel general realization theory.

## 3. Executed learned recurrent experiment

The prior experiment supplied the exact poles and weights. Here the readout is fitted on 24 independent seeded train sequences per case, length 192, with bounded uniform observation noise ±.01. A disjoint 12-sequence validation set chooses among 9 one-pole and 36 two-pole candidates, all stable. Five additional fixed FIR/instantaneous designs use identical training data. Test comprises 24 new sequences per regime (iid, 24-sample persistent blocks, alternating sign random amplitude), 144 test trajectories, 27,648 test time points. Separate seed ranges and deterministic xorshift streams; not independent empirical replicates. Test inputs known to all predictors; outcomes noiseless latent filter responses, not future unknown-input forecasting. Validation noise is also included in residual-based event probabilities, so probabilities can be overdispersed against noiseless labels. Validation is reused for candidate selection and calibration, not an independent calibration set. The selected readout already uses train only; no extra validation refit.

True weights .6,.4; both true pole pairs are in the grid, a favorable well-specified setting. Selected two-pole pairs match the truth in both cases; fitted weights (.600115,.399659) and (.609145,.390028). Single-pole selects .7 and .95, respectively. This is successful recovery within a discrete candidate family, not a confidence certificate for unknown continuous poles.

| True poles | Test input | One state RMSE | Two state RMSE | FIR2 RMSE | FIR64 RMSE |
|---|---|---:|---:|---:|---:|
| .7,.97 | iid | .023768 | .00003090 | .087427 | .003514 |
| .7,.97 | block | .098857 | .00007537 | .250494 | .012533 |
| .7,.97 | alternating | .011320 | .00002259 | .053333 | .001862 |
| .95,.97 | iid | .006430 | .00022830 | .073786 | .004588 |
| .95,.97 | block | .026397 | .00084936 | .293694 | .018301 |
| .95,.97 | alternating | .003251 | .00012558 | .038399 | .002398 |

Two-state has lower held-out RMSE than all fitted comparators in all six cells. For block excitation near-coincident case, two-state RMSE .000849 vs FIR64 .018301 (95.36% reduction) and single .026397. Paired 4000-resample trajectory bootstrap FIR64 minus two-state MSE .0003342, descriptive 95% range [.0002560,.0004235]. For separated case block, .00015708 [.00012099,.00020100]. The learned single-state model also beats FIR64 on some but not all regimes. In particular near-coincident block inputs expose its error despite near-redundancy on iid inputs. Test response-event threshold abs(y)>=.25; block event log losses two/FIR64/single .005992/.024700/.325473 (separated), .010966/.087271/.136954 (near). Near-coincident alternating regime has zero events, and two, single, FIR32, FIR64 all tie at .000433745 log loss. For near-coincident iid and separated alternating, descriptive FIR64 minus two-state log-loss ranges include zero. Do not claim uniform event superiority or critical-transition validation. Full per-trajectory scores, candidate validation losses, learned weights and bootstrap contrasts archived; deterministic input generator regenerates trajectories.

Deployable normalized two-state recurrence has 2 state slots, 2 pole coefficients and 3 affine readout parameters (5 learned/selected scalar coefficients, complements computed once), 6 scalar multiplies and 4 adds per update with bias. FIR64 uses 63 history slots plus current input, 65 readout parameters, 64 multiplications and 64 adds with bias (plus buffer maintenance). FIR2 is cheaper than two-state by arithmetic and storage (1 past slot). All methods same evaluation examples; comparisons at unequal cost points on a toy tradeoff, not matched total budget. Training includes 50 candidate linear fits per case with different matrix sizes; no hardware timing or complete lifecycle FLOPs. Test scoring mutation only checks held-out response labels do not affect fixed predictions/probabilities, not full raw training-data ingestion.

## 4. Real Pythia sensitivity: shrink cross terms rather than add complexity

Reuse prior archived 74 checkpoints (input blob 977f2a8374f75eb4237a32779307732c2896b98b), 14 held-size/time folds, 168 predictions, 19 threshold events abs(change)>=.02. Both corpora of held size excluded from fitting and calibration; train destinations strictly before origin, calibration destinations equal origin. Modify prior frozen feature design only by shrinking final four standardized cross-recurrence features by 1/sqrt(10) or 1/10, equivalent to penalties 100 and 1000 vs 10 on other columns. No held-out selection. Retain all previous comparators and event calibrations; recurrence uses available checkpoint cadence, not uniform token time if missing. Event logistic convergence checked for every fit.

| Model | MSE x1000 | Brier | Event log loss |
|---|---:|---:|---:|
| Persistence | .184555 | .102820 | .365703 |
| Historical mean | .513265 | .195410 | .593417 |
| Historical drift | .331962 | .125408 | .431949 |
| Common driver | .242616 | .104641 | .389142 |
| Own recurrence | .245798 | .104512 | .389647 |
| Cross recurrence, original | .243179 | .105783 | .394247 |
| Cross recurrence, 10x penalty | .245072 | .104676 | .390230 |
| Cross recurrence, 100x penalty | .245715 | .104529 | .389707 |

Increasing interaction penalty reduces event loss monotonically toward the own-recurrence model, but worsens point MSE. At 100x penalty, original-minus-strong log loss .004540, descriptive 95% size-bootstrap range [.000570,.008779]; common-minus-strong -.000565 [-.003388,.002133]; own-recurrence-minus-strong -.0000599 [-.0001223,-.00000395]. Persistence remains best point and tied best event predictor with prevalence; the strong model still has 33.1% higher point MSE and 6.56% higher log loss than persistence. All 168 raw held-out destinations changed by mutation audit without changing corresponding predictions. Repeated archived panel reuse and only seven dependent sizes preclude population inference; ranges are descriptive, not independent confirmation. This does not establish that causal interactions are zero; it establishes a lack of incremental forecast advantage for this family and penalty sensitivity.

## 5. External evidence, falsifiable next test, limitations

S4 (Gu, Goel, Re, ICLR 2022, https://arxiv.org/abs/2111.00396) demonstrates structured state-space sequence models on long-range tasks. Mamba (Gu, Dao, https://arxiv.org/abs/2312.00752, 2023) reports favorable throughput and model-size comparisons with its own baselines; these results support recurrent architectures as a serious efficiency direction but do not verify sleep-induced reorganization or capability coupling. A falsifiable next test is to learn off-grid poles from mixed excitation, then test transfer to withheld persistence durations and nonlinear feedback interventions, comparing an equal arithmetic-budget FIR/recurrent network and including fit costs. A larger model with learned recurrence is not automatically inferior; performance at equal lifecycle cost remains open.

The experiment is a deliberately simple, well-specified linear system rather than a neural language model; known test inputs, favorable candidate grid, output noise only during training/calibration, and repeated real panel are limitations. No empirical LLM bifurcation, causal interaction, architecture-level parameter compression or measured inference speed established. Source cores refetched and rerun, byte-identical archive and SVG; standalone Node wrapper and visual rendering not independently checked. The mathematical results are analytical, not machine-checked. The synthetic output archive stores per-sequence scores rather than all raw time series, which are regenerated by the deterministic source.
