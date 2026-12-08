# 2026-12-07 — Off-grid nonlinear feedback, hidden cancellation and spectral crossing

Parent 87aac48 (PR #8, 452 commits at inspection). Frozen protocol ec0356f; synthetic and real sources 7c87fec, 6f8c92d before scoring. Numerical archive 2c4dbb1; figure cefe4ff; exploratory spectral follow-up b3582b4; independent refetch audit 72b3eb2. No paid compute.

## 1. Identification and projection

For a continuous bounded capability vector x in [0,1]^d, the null dx_i/dt=x_i(1-x_i) f_i(x_i,u), and alternative dx_i/dt=x_i(1-x_i)[f_i(x_i,u)+sum_j g_ij(x_i,x_j,u)] are forward invariant under locally Lipschitz bounded coefficients and admissible driver trajectories. At matched own initial state and full driver trajectory the null gives identical own trajectories regardless of selective changes in other states (uniqueness). A nonzero contrast falsifies that null if the intervention is truly selective; unobserved common-driver changes invalidate the argument. At an equilibrium with frozen driver, the Jacobian determines local hyperbolic stability, not along an arbitrary training trajectory. Independent excitation or randomized selective interventions are needed; observing multiple runs with identical confounding does not suffice.

Constructed discrete model:
x'=tanh((1+mu)x+x^3/3+.4u+x(.8 z1-1.2 z2)), zi'=ai zi+(1-ai)x^2, a=(.737,.963). The cube [-1,1] x [0,1]^2 is invariant. Let w=(w1,w2), D=diag(a,b), and s=wz. The instantaneous signed feedback is s, but s'=wDz+w(I-D)1 x^2. A Markov quotient (x,s) valid for all states is possible iff wD lies in span(w) (for nontrivial w and admissible nonzero x). Necessity follows by perturbing z within an interior fiber of w; sufficiency by writing wD=cw. In particular unequal poles and two nonzero weights prevent this exact linear quotient. This is not a general nonlinear minimality theorem or a claim about weight counts in LLMs.

Clamp x to a fixed nonzero value and match u, mu across two runs; let delta be a selective hidden-state displacement within the box. The difference in the transformed *prospective* response (before clamping x for the next update), divided by x, equals R_h=wD^h delta. Its first two samples identify delta noiselessly when det([w;wD])=w1*w2*(b-a) is nonzero. For initial cancellation delta=(w2,-w1)*k, R_0=0 but R_1=w1*w2*(a-b)*k, nonzero. The smallest singular value of this two-row matrix controls amplification of bounded error in the inferred delta; at x near zero raw response differences are suppressed. Thus magnitude pruning based on an instantaneous null response can delete a process that is observable only after delay. With both poles unequal, an exact two-state memory can be efficient even when one signed projection fits a static measurement perfectly. This is elementary observability applied to our nonlinear clamped response; no new general theorem claimed. Compare null and alternative at identical driver including hidden factors; in real neural networks intervention selectivity remains unverified.

At u=0, origin Jacobian diag(1+mu,a,b). Origin hyperbolically stable for -2<mu<0, unstable for mu>0. At mu=0, local center manifold zi=x^2+O(x^4), giving cubic coefficient -.4 and a local supercritical pitchfork under symmetry and transversality. This is local and does not guarantee stability of the nonzero branches far away.

## 2. Off-grid identification with autonomous test simulation

Fit transformed labels with uniform noise ±.003; exact observed x during training, known mu and input. Use 16 training and 8 validation sequences, 160 updates, deterministic LCG. Coarse pole grid does not contain truth, then coordinate refinement to .001 resolution; 149 candidate/other fits total, selected models fit train only. True poles .737,.963 recovered by the two-state model; learned coefficients alpha=.999652414, c=.334234561, driver=.400323464, memory weights .799999258,-1.199169068. One-state selects .99. Truth is in final candidate lattice and functional model class; exact pole recovery is not unrestricted system identification.

Test: 48 sequences, 7680 steps, new seed ranges and three input regimes, initial state and entire exogenous input supplied, no teacher forcing. All models receive identical examples. No separate test mutation for synthetic labels, but rollout source only reads initial x, mu and u.

| Method | iid RMSE | block RMSE | unforced mu=.06 RMSE |
|---|---:|---:|---:|
| flexible instantaneous | .248447 | .253855 | .379014 |
| one state | .129714 | .122433 | .250983 |
| two states | .000964 | .000288 | .001666 |
| FIR2 | .267904 | .295178 | .379508 |
| FIR6 | .263712 | .284579 | .379343 |
| FIR32 | .148309 | .105796 | .337540 |
| FIR64 | .051633 | .025696 | .077495 |

FIR64-minus-two MSE in block .000660182, paired trajectory descriptive 95% bootstrap [.000453613,.000935247]. All three conditions favor two-state reconstruction. Endpoint threshold |x_T|>=.25 has 12 events in iid and block, zero in unforced; two-state and FIR64 both classify all 48 correctly. This is deterministic endpoint classification, not calibrated event probabilities or transition/bifurcation forecasting. Adjacent LCG seeds produce particularly similar unforced initial states (first .1161977, next .1162597); this is weak coverage and bootstrap is not an independent population confidence interval. Do not infer superiority for critical event classification.

With common base arithmetic excluded and x^2 shared, factored implementation uses two states, 2 pole + 2 feedback coefficients, 7 multiplications and 3 additions per update for the recurrence/readout, vs FIR6 six state slots and 6 coefficients, 7 multiplications and 5 additions; both need the final common sum. Counts are algebraic potential deployment with factored readout, not measurements of executed JS; no hardware timing, storage management, tanh cost, or full fitting cost. FIR64 has 64 past squared-state slots and 64 weights. This shows favorable toy arithmetic tradeoff at matched approximate incremental multiplications, not an LLM architecture or equal lifecycle cost. Search cost is not free.

## 3. Exploratory secondary spectral crossing

A post hoc check following the unforced transient examines stability at actual nonzero equilibria, not fitted coefficients treated as arbitrary LLM Jacobians. For a general fitted map with alpha x+c x^3+e x^5+x(wz)+mu x inside tanh at u=0, equilibrium zi=x^2 and mu=atanh(x)/x-alpha-(c+w1+w2)x^2-e x^4. Its arrowhead Jacobian has A=(1-x^2)(alpha+mu+(3c+w1+w2)x^2+5e x^4), B_i=(1-x^2)x w_i, C_i=2(1-a_i)x, diagonal hidden block D. Characteristic polynomial is (l-A)(l-a)(l-b)-B1 C1(l-b)-B2 C2(l-a). At each sampled equilibrium, solve real root r in [0,.8], obtain remaining quadratic by trace and determinant. Bisection on the complex pair modulus on [.01,.02] yields:

| Quantity | Teacher | Learned two-state |
|---|---:|---:|
| origin +1 crossing mu | 0 | .000347586 |
| cubic at own origin criticality | -.4 | -.398268583 |
| nonzero-branch complex unit modulus mu | .011284769 | .011570813 |
| x at crossing | .166784794 | .166680785 |
| remaining real eigenvalue | .700101837 | .700145110 |
| pair discriminant | -.002887969 | -.002873067 |

At mu=.01/.02, teacher pair moduli .998240/1.010304, learned .997826/1.010054. At .06 both ~1.036973. Numerically the learned model retains a secondary loss of local branch stability with threshold error .000286044. This is an exploratory constructed-system spectral crossing, not proof of a Neimark–Sacker bifurcation (nondegeneracy, resonance, transversality and nonlinear coefficient not certified), global limit cycle or real LLM transition. Characteristic residuals near 1e-17 do not constitute interval arithmetic. This is stronger than merely matching the equilibrium cubic but no theorem that the learning algorithm will preserve stability for arbitrary systems.

## 4. Pythia real-data negative result

Reused pinned 74-checkpoint input blob 977f2a8374f75eb4237a32779307732c2896b98b. Same 14 chronological held-size folds, training destinations strictly before origin, calibration at origin, entire held size excluded; 168 predictions, 19 events abs(change)>=.02. Add task-specific deviations from mean of the other five capabilities at recurrence rates .5 and .9, and interactions with own current score. 24 added columns (own coordinate zero, dependent columns possible); relative penalty 10x on standardized added columns, train-only standardization. Retain prior comparators. Deviation model retains aggregate cross terms at original penalty; sensitivity not tuned on outcomes.

| Model | MSE x1000 | Brier | event log loss |
|---|---:|---:|---:|
| Persistence | .184555 | .102820 | .365703 |
| Historical mean | .513265 | .195410 | .593417 |
| Common | .242616 | .104641 | .389142 |
| Own recurrence | .245798 | .104512 | .389647 |
| Aggregate cross recurrence | .243179 | .105783 | .394247 |
| Task deviation recurrence | .255763 | .103415 | .392255 |

Task deviations modestly improve event log loss over aggregate cross recurrence but worsen point MSE; do not beat persistence or common-driver on either metric. Common-minus-deviation log loss -.0031136, paired size-bootstrap range [-.0134202,.0063227]; aggregate-minus-deviation +.0019916 [-.0080162,.0111505]. Persistence-minus-deviation -.0265519 [-.1309008,.0524189]. Brier modestly improves over common but not persistence. All 168 raw held-out destination mutations leave predictions unchanged. No independent replication, only seven dependent model sizes; ranges descriptive. No causal inference or evidence of actual LLM bifurcation. Repeated panel reuse is now a material constraint; further confirmatory testing should require a genuinely new multi-trajectory panel or a selective intervention, not more variants on the same 19 events.

## 5. Precedents and next test

Piroddi (2008), Simulation error minimisation methods for NARX model identification, https://www.inderscience.com/info/e_inarticle.php?artid=20548, is directly relevant to the distinction between teacher-forced prediction and autonomous simulation error. Gu and Dao, Mamba (2023), https://arxiv.org/abs/2312.00752, gives independent architecture-level evidence for efficient selective state-space models, not evidence of sleep-induced compactification or capability coupling. The current result is a well-specified toy system using a known family, not a new general state-space identification method. Next: vary hidden excitation independently, hold out teacher parameter pairs and noise/driver regimes, fit a less well-specified class, compare at complete measured lifecycle budgets, and attempt to certify the secondary bifurcation type only after verifying nonlinear conditions. For the real track, obtain an independent family panel before further model selection. Reproduction from refetched cores is byte-identical for numeric results, SVG and stability archive. Standalone Node execution and visual SVG rendering not independently checked. No paid compute.
