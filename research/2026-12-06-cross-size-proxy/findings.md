# 2026-12-06 — Held-out size extrapolation and aggregate-driver proxies

## Empirical findings

Continues PR #8 from e1d203a. Source DataDecide CSV https://github.com/allenai/DataDecide/blob/main/perplexity_metrics_by_group.csv (blob e71f26c1f45c3d89e6b90582ace7ffa22599f770); prior analysis used 60M/90M only. This is a new size holdout within the same archive, not independent study replication. Protocol frozen at 4a14dd2 and code at b45e961. Training uses 60M/90M exclusively; held-out test sizes 150M/300M, and exact corpus label is excluded across sizes. All training endpoints precede or equal forecast origin. Separate earlier validation and calibration folds/origins. Calibration fit differs from final refit; not a guarantee of exchangeable residuals. Run identifiers are not verified independent seeds. Related corpus recipes cross folds.

2,266 eligible domain targets, 2,211 scored, 55 missing (5 group-origin vectors), 18 large-change events. 25 exact corpus labels. 256 group identifiers overall (150 training sizes, 106 test sizes). Forecast count 22,110 scored across ten methods. Bounded domain score 1/(1+log PPL); not semantic capability accuracy. See summary.json for precision and coverage.

| Model | MSE x 10^-6 | Brier | Log loss |
|---|---:|---:|---:|
| persistence | 1.485361 | 0.008561 | 0.059216 |
| historical | 0.983619 | 0.008555 | 0.059156 |
| common | 0.662713 | 0.008905 | 0.059531 |
| proxy | 0.824814 | 0.008249 | 0.057941 |
| additive | 0.800353 | 0.008478 | 0.058235 |
| mixed | 0.758653 | 0.008751 | 0.058724 |
| commonAnchored | 0.675219 | 0.008965 | 0.059579 |
| proxyAnchored | 0.828230 | 0.008292 | 0.057930 |
| additiveAnchored | 0.802889 | 0.008503 | 0.058333 |
| mixedAnchored | 0.750019 | 0.008594 | 0.058611 |
| Training event prevalence | N/A | 0.007720 | 0.034685 |

Mixed anchored improves point MSE 49.51% vs persistence and 9.44% vs aggregate proxy anchored, but is 11.08% worse than own-driver anchored. Own-driver unanchored wins at both sizes and pooled. Nonlinear-minus-proxy improvement is only clear as a pooled descriptive difference; paired equal-corpus bootstrap comparator-minus-mixed MSE interval [-6.427e-9,1.608e-7] spans zero. Own-driver anchored minus mixed interval [-1.625e-7,-7.730e-9] favors own-driver, with only 9/25 corpora favoring mixed. Dependence between corpus recipes limits population inference. Neither proxy nor full state wins over own history. Aggregate proxy uses other domains, so is NOT an exogenous causal common-driver null. Extrapolating log size outside training range may worsen larger feature models; not evidence of absence of causal coupling.

Event forecasts are weak: the simple smoothed per-domain training event prevalence beats all residual calibrators on both pooled Brier and log loss. These are large changes, not critical transitions. A probability forecaster must beat base-rate prediction before claiming useful warning. Only 18 events; no independent calibration guarantee.

## Mathematical direction: aggregate sufficiency, projection and criticality

Let X be the full available state/history, U observed drivers, Z=P X a projected summary, and Y a scalar future score. Define sigma fields H=sigma(Z,U) subset G=sigma(X,U), with Y square integrable. By the tower property and orthogonality of conditional expectation,

E[(Y-E[Y|H])^2] - E[(Y-E[Y|G])^2] = E[(E[Y|G]-E[Y|H])^2].

Proof: write Y-E[Y|H]=(Y-E[Y|G])+(E[Y|G]-E[Y|H]); cross term vanishes conditioning on G. Thus the Bayes risk gain of full coordinates is exactly conditional mean information beyond the aggregate. This is an established projection identity; finite-sample fits can reverse the inequality, and even positive gain cannot distinguish hidden common causes from endogenous coupling. The empirical comparisons above are not estimates of this identity without additional assumptions.

For a bounded state map F(x,u) on a compact convex domain K, define the fiber defect d(z,u)=sup_{Px=Px'=z} ||PF(x,u)-PF(x',u)||. Every deterministic reduced predictor g has worst one-step error on that fiber at least d(z,u)/2 by triangle inequality. Choosing any admissible section S(z) gives g(z,u)=PF(S(z),u) with one-step error <= d(z,u). For uniform d<=epsilon and reduced predictor Lipschitz L on PK, under identical drivers, error starting at e0 satisfies e_{t+1}<=L e_t+epsilon; e_t<=L^t e0+epsilon sum_{j=0}^{t-1}L^j. For any L_q-Lipschitz scalar score q on projected states, a threshold event on |q(z_{t+1})-q(z_t)| is preserved if full event magnitude differs from threshold by more than L_q(e_t+e_{t+1}). This is a sufficient finite-horizon fidelity certificate, not a bifurcation certificate.

Exact closure itself does not preserve all full critical modes: bounded map F(s,d)=(a s,tanh(k d)) for |a|<1, k>=0, projected P(s,d)=s, has zero fiber defect for all k; the full origin changes stability at k=1 while the quotient remains stable. For k>1 a nonzero pair of equilibria exists by continuity/oddness and strict concavity of tanh(k d) on d>0. No projected trajectory detects that change. The hidden contrast can be an interaction mode in capability coordinates x=(s+d)/2, y=(s-d)/2. Selective difference interventions and readouts are needed to expose it. The full map is bounded on the (s,d) cube; in capability coordinates the admissible domain is its linear image. Thus observable compression can remove the very critical modes we want to preserve. Neither fiber closure nor conditional predictive sufficiency imply architectural parameter or compute reduction.

Falsifiable experimental prediction: paired capability perturbations matched on aggregate and observed drivers should produce distinguishable future aggregate responses if the projected fiber defect is positive above measurement error. A null result only bounds effects on sampled fibers; a selective hidden-mode readout is required to test hidden instability. For real LLMs, distinguish independent seed trajectories and genuine selective interventions from shared training drivers.

## Verification and blockers

Two completed executions of committed study function produced identical displayed aggregate metrics; a combined repeated/mutation execution timed out, so the planned raw mutation audit is NOT claimed. A scoring-only mutation invariant in the source is not a raw leakage test. Standalone Node filesystem wrapper not separately tested. SVG generated from numerical archive; no independent visual rendering. No new task-level data, architecture training, actual parameter or compute savings, causal effects or measured bifurcations established. DataDecide downstream evaluation archive and PolyPythias are public but not retrieved here; EleutherAI/pythia polypythias directory contains training_maps.tsv and plotting notebook, no direct downstream table. No paid compute.

### Follow-up verification (same milestone)
A third clean execution from refetched source and upstream blob exactly reproduced the complete committed summary (including tuning, per-corpus results and uncertainty). Both individual forecast CSVs are committed (2,266 eligible domain rows). A separate raw-data mutation execution subsequently passed: doubled perplexities in 19 held-out destination rows at step 21,250 (fold 0), changing 198 scored domain targets; all 1,144 forecast vectors at origin 20,000 (11,440 method forecasts and associated event probabilities) and all selected hyperparameters remained identical to refetched archives. See [raw-mutation-audit.json](raw-mutation-audit.json). This supersedes the earlier timeout statement above; the standalone wrapper and plot rendering remain untested.
