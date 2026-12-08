# 2026-12-06 — Rolling-origin Pythia panel and excitation after nuisance removal

Protocol dca890d02730ce1cca722c68e98f32b2a51ab9f8; previous head f8a4900e8a87821365d5965623b05da0813610fc. Retrospective evaluation of archived upstream Pythia scores, not new seeds. Input blob 977f2a8374f75eb4237a32779307732c2896b98b. No paid compute.

## Identifiability after conditioning on a common driver

On the interior of [-1,1]^n, a bounded controlled continuous-time model is dx_i/dt=(1-x_i^2)(a_i(x_i,u)+b_i(x,u)), with locally Lipschitz vector field (uniformly on bounded drivers, existence/uniqueness assumed), so faces are invariant and the cube is invariant. Null b_i=0; alternative permits cross-state dependence. In discrete time use tanh of corresponding preactivation. A single trajectory under an unrestricted injective driver can be interpolated by a separable null (on a finite dataset smooth interpolation suffices). At a verified frozen-input equilibrium, continuous-time strictly negative real parts or discrete-time strictly subunit multipliers are sufficient for local exponential stability. Along nonstationary trajectories use variational propagators, not instantaneous eigenvalues. No fitted observational regression establishes endogenous stability.

Local finite experiment: write response y = D alpha + X beta + e, where D collects own-state and driver nuisance features and X collects other-state intervention or interaction features, with common fixed coordinates across replicas. Let R=I-DD^+ be the orthogonal residual projector. Then beta is uniquely identifiable in the noise-free finite feature model iff RX has full column rank: if RXv=0, Xv lies in col(D) and can be canceled by a nuisance coefficient; conversely residualizing gives Ry=RX beta+Re. If identifiable, ||beta_hat-beta|| <= ||Re|| / sigma_min(RX). For a proposed interaction beta, ||RX beta|| is the distance to the common-driver prediction space. Under a deterministic residual-space noise radius eta for both hypotheses, if ||RX beta||>2 eta their noise balls (alternative versus null) are disjoint; if <=2 eta they overlap. This is partial regression / linear algebra specialized to local intervention identifiability, not a new general theorem. A flexible nuisance space can destroy excitation even when X itself has full rank. In nonlinear systems this applies to a specified local Taylor model with remainder included in eta; not arbitrary vector fields. Factorial randomized pulses and replicated initial states at matched driver values can create residual excitation; independent seeds alone do not exclude latent drivers.

## Compactification

For a local response operator H and retained map P, exact preservation on an admissible linear intervention subspace S is equivalent to ker(P|S) subset ker(H|S). In a finite design the same criterion applies after nuisance removal to H=RX. If P discards a unit vector v in S with ||Hv||>0, any decoder predicts the same output for +v and -v; worst-case response error >= ||Hv|| by the triangle inequality. For orthogonal rank-r projection on S, best worst-case error is sigma_(r+1)(H|S) by SVD and the minmax principle. Response lower bound, not a parameter/compute lower bound. Compare independently deployable networks on the same held-out tasks and inference budget (including decoding, search, overhead and latency), with teacher-derived and random initialization controls. No architecture test in this run.

## Measured forecast comparison

7 sizes, 30 archived paired transitions, 84 distinct held-out task targets, 10 absolute contrast-change events, 420 method forecasts. Rolling origins 93000 and 113000; no transition ending after forecast origin is fitted. Each held-out size excluded entirely; inner validation holds out another size at the previous destination. Six inner validation residuals per task reused for tuning and probability calibration. Both corpora share evaluation items; sizes share training data and are not independent draws.

| method | MSE x1000 | Brier | Log loss |
|---|---:|---:|---:|
| persistence | 0.250127 | 0.125000 | 0.415626 |
| historical | 0.297507 | 0.137463 | 0.442566 |
| common | 0.292691 | 0.145461 | 0.454614 |
| additive | 0.287659 | 0.166109 | 0.509239 |
| mixed | 0.268010 | 0.167039 | 0.507705 |

Mixed MSE improves 8.43% over common and 6.83% over additive but is 7.15% worse than persistence. All comparator-minus-mixed MSE bootstrap intervals span zero. Mixed beats common on 5/7 sizes and persistence on 3/7. Persistence wins all aggregate metrics; its log-loss advantage survives deleting any one size from scoring. Cluster bootstrap (4000 resamples, size blocks) and deletion ranges are descriptive sensitivity, not dependable population confidence intervals with seven dependent size clusters. Event is absolute change >=.02, not a bifurcation. Retrospective design cannot establish causality.

Independent seed candidates: https://huggingface.co/datasets/EleutherAI/polypythias-evals/tree/main and https://huggingface.co/datasets/allenai/DataDecide-eval-results. Multiple training seeds with checkpoint evaluations; local direct retrieval failed DNS. No new seed data incorporated. Future independent test should freeze subset and exact metrics, hold out complete seeds and chronological destinations, assess driver-matched residual excitation, compare forecasts. Seed variability includes initialization and data order; not a selective semantic intervention.

## Verification and limitations

Exact study function executed twice in JS with identical serialized results. Fold-local scoring target mutation leaves all 420 predictions, probabilities and penalties unchanged. This is a limited dataflow check: legitimate prior checkpoints remain features in later folds; mutation is in the scoring path, not a whole pipeline leakage proof. No independent Node filesystem execution in this run. SVG generated from numerical results, not independently visually rendered. Features and event threshold chosen retrospectively as documented. No new trained models, genuine semantic interventions, LLM bifurcation or architecture result. All individual forecasts archived.
