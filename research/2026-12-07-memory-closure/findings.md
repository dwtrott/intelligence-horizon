# 2026-12-07 — Eliminated stable modes become memory, not free compression

Parent c0e9ef756588dc1fccf2dd6ca5335298f4d8f4a5, PR #8. Protocol 68d20ae5432ecdda98725f8fbc3b09635086d426; source ca233dc6ca2bb582cf0b7ab254baeece848b28e6 before scoring. No paid compute.

## Exact closure and nonuniform criticality

Extend the prior bounded example to F(x,y)=(tanh((1+mu)x+x^3/3+bxy), lambda*y+(1-lambda)*x^2), x in [-1,1], y in [0,1], 0<lambda<1. This rectangle is invariant by convexity and bounded tanh. At frozen mu the origin is an equilibrium, with J=diag(1+mu,lambda). For -2<mu<0 it is locally asymptotically stable, for mu>0 unstable; at mu=0 the unit eigenvalue requires nonlinear analysis. For each fixed lambda<1, center manifold y=x^2+O(x^3) at mu=0 yields effective cubic b; local nonzero branches and cubic sign are as in the previous milestone. These are local claims, not uniform as lambda approaches 1, where a second multiplier becomes critical.

Exact elimination by iterating the hidden recurrence gives
    y_t=lambda^t*y_0+(1-lambda)*sum_{j=0}^{t-1}lambda^j*x_{t-1-j}^2.
Thus an exact observed evolution can be written solely in x history and initial y, but is generally NOT a one-dimensional Markov state. With y0=0, discard all but L history samples; for t>=L the error in y is at most lambda^L, for t<L zero. For arbitrary y0 in [0,1], t>=L, the exact remainder equals lambda^L*y_(t-L), so the same bound holds. By tanh's 1-Lipschitz property the absolute one-step x-update error at the same observed history is at most |b x_t| lambda^L. These are conditional one-step bounds, not free-running trajectory guarantees. A sufficient memory length for a uniform hidden-state error epsilon in (0,1) is ceil(log(epsilon)/log(lambda)); at epsilon=.01 lengths are 7,44,459 for lambda=.5,.9,.99. The bound grows asymptotically as log(1/epsilon)/(1-lambda). Instantaneous slaving error e_t=y_t-x_t^2 satisfies e_(t+1)=lambda e_t+x_t^2-x_(t+1)^2, hence |e_t|<=lambda^t|e_0|+D(1-lambda^t)/(1-lambda), D=max absolute successive squared-state changes. Stability of a discarded mode does not ensure fast relaxation. The cubic coefficient stays b while the transient timescale diverges.

Non-Markov obstruction: fix x!=0, b!=0 and the driver mu. Two allowed hidden values 0,1 yield distinct next x values f0,f1. Every deterministic Markov predictor G(x,mu) has worst-case absolute error >=|f1-f0|/2 on these two states by the triangle inequality. Exact closure fails on the full rectangle even if one restricted trajectory admits a good fit. This is a special elementary example of memory closure in Mori–Zwanzig model reduction, not a new general theorem. References: Chorin, Hald, Kupferman (2000), https://doi.org/10.1073/pnas.97.7.2968 ; Gouasmi et al. (2017), https://doi.org/10.1098/rspa.2017.0385 .

Selective intervention: at nonzero x and frozen mu, artanh(x_next)/x-(1+mu)-x^2/3 = b*y. A selective paired hidden-state perturbation delta with an experimentally clamped identical x and driver thereafter creates a hidden difference lambda^h*delta, hence a transformed response difference b*lambda^h*delta after h steps. A nonzero initial response and successive ratios identify lambda in the ideal noiseless model (b identifiable if delta calibrated). Without selective intervention or known hidden-state scale, only products may be identified; a latent driver can mimic the response. Inverse tanh and division require measurements away from saturation and zero, respectively. A fully separable common-driver null x_i'=f_i(x_i,u) predicts zero selective cross-response at fixed own state and driver; the continuous-time counterpart dot x_i=x_i(1-x_i) f_i(x_i,u), versus addition of bounded locally Lipschitz cross terms inside the factor, preserves the cube. Identifying the true driver and independent replicated interventions is necessary. Do not infer Jacobian eigenvalues from training trends.

## Executed constructed model

300 updates at each lambda, mu=.02, b=-1, x0=.1,y0=0. L=1,4,16,64 and instantaneous y=x^2 comparator. Oracle-history one-step x RMSE:
| lambda | L=1 | L=4 | L=16 | L=64 | slaving |
|---|---:|---:|---:|---:|---:|
| .5 | .00128880 | .000160432 | 3.84376e-8 | 4.53247e-18 | .0000705770 |
| .9 | .00236466 | .00171568 | .000474531 | .00000272470 | .000212068 |
| .99 | .00312255 | .00298398 | .00247828 | .00117307 | .00352288 |

All 3600 truncated-history one-step checks satisfy both bounds within floating-point tolerance (max reported excess 5.56e-17). For lambda=.99, 64-lag memory is still imperfect but beats instantaneous slaving on this trajectory. At faster rates slaving can beat shorter memory. Not empirical intelligence data. Exact recursive compression to a single sufficient statistic y still stores one scalar; raw L-lag history can cost MORE than retaining the hidden mode. No parameter or compute reduction follows from reduced observed dimension.

## Real-data comparison

Reused 74 Pythia ordinary/dedup evaluations, 7 sizes, 6 task accuracies, 14 held-size chronological folds. Unlike prior signed-contrast study, forecast absolute accuracies separately in each corpus. 168 targets, 19 absolute changes >=.02. Both corpora of held size excluded from training and calibration, earlier transition ends strictly before origin, separate calibration transition ends at origin. Polynomial own-state ridge, task-specific terms and known size/time/corpus form flexible measured-driver comparator; own history augmentation followed by current and historical other-task aggregates. These are predictive regressions, not causal vector fields. Historical mean and extrapolated historical drift are distinct baselines.

| Model | MSE x 1000 | Brier | event log loss |
|---|---:|---:|---:|
| Persistence | .184555 | .102820 | .365703 |
| Historical mean | .513265 | .195410 | .593417 |
| Historical drift | .331962 | .125408 | .431949 |
| Common driver | .242616 | .097534 | .349479 |
| History common | .253540 | .100032 | .356626 |
| Cross current | .365322 | .120715 | .401368 |
| Cross memory | .406036 | .135925 | .441034 |
| Calibration prevalence | — | .102820 | .365703 |

Persistence wins point forecasting, common driver wins pooled event scoring. Cross-memory point MSE 120.0% higher than persistence and 60.1% higher than history-common; event log loss 23.7% higher than history-common. Cross-memory loses to cross-current on event log loss at all seven sizes and both origins. Paired size-bootstrap 4000 draws: history-common minus cross-memory log loss -0.08441, descriptive 95% range [-.12114,-.04002]; MSE difference x1000 -0.15250 [-.39205,.03156]. Common minus cross-memory log loss -0.09156 [-.12689,-.04474]. These are descriptive resampling ranges, not calibrated confidence intervals from independent runs. Shared model families, two origins, missing early checkpoints and only 19 events limit inference. Persistence's residual event predictor equals calibration prevalence in this panel. No independent replication. Cross aggregates could be proxies for shared drivers; poor performance does not rule out endogenous coupling.

![Computed forecast and memory errors](summary.svg)

## Verification, costs, decisions and next gate

All 14 outer folds independently mutated every raw held-size destination accuracy (168 changes) before constructing features; point forecasts, calibrated probabilities and prevalence were unchanged. This checks the stated destination leakage path, not all preprocessing or prior researcher exposure. Fetched source core executed repeatedly, results/memory/SVG identical. Archived all individual forecasts and all synthetic states. Standalone Node CLI not separately executed, SVG not visually inspected. Fixed basis, ridge, horizon, threshold and split scheme are investigator choices; no post-scoring tuning. No new architecture or actual inference measurements, no empirical LLM bifurcation or causal claim. No paid compute. The preceding architecture experiments remain descriptive, not budget matched.

Next falsifiable gate: compare finite-memory reduced nonlinear recurrent models with compact Markov state-space realizations under controlled hidden relaxation rates and held-out intervention sequences; count storage, operation costs and measured latency including history and sleep. Use independently randomized schedules and selective capability interventions to distinguish causal interaction from shared-driver memory. Prioritize real independent trajectories before more reanalysis of the same late-stage Pythia panel.
