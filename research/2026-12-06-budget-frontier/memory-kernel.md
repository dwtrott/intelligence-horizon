# 2026-12-06 — Identifying hidden dynamical memory from intervention responses

## Bounded model and null

Let the full discrete-time state be (x,y) in a compact product of cubes and F(x,y,u) a smooth bounded update, for example a coordinatewise tanh of affine and nonlinear terms. Here u denotes controlled external drivers. A coordinate-separable common-driver null on the measured capabilities is x_i'=f_i(x_i,u), possibly with own-history terms and an explicitly declared exogenous latent driver; cross-state perturbations do not affect the other measured capability's conditional response if the entire driver is held fixed. The alternative permits hidden endogenous mediator y with both x->y and y->x dependence. An arbitrary unmeasured driver that itself changes with interventions is observationally indistinguishable from some hidden mediators; the exclusion restriction is essential. This local calculation concerns a true fixed point at fixed driver, not a moving training trajectory.

At the fixed point write the Jacobian J=[[A,B],[C,D]]. For linearized dynamics x_{t+1}=A x_t+B y_t+u_t, y_{t+1}=C x_t+D y_t, assume full actuation and measurement of x, no direct input to y, and reset y_0=0. Input is expressed in calibrated x perturbation units. Exact elimination by induction gives

y_t=D^t y_0+sum_{s=0}^{t-1} D^{t-1-s} C x_s,

x_{t+1}=A x_t+u_t+B D^t y_0+sum_{j=0}^{t-1} K_j x_{t-1-j},  K_j=B D^j C.

The exact projected model generally has memory even if D is Schur stable. If ||D||<=d<1, bounded ||x||<=X, discarding coefficients j>=L introduces at most X||B||||C|| d^L/(1-d) one-step error plus the hidden-initial-state term ||B||d^t||y_0||. This bounds a linearization or a bounded sequence input to the kernel, not the nonlinear full-system approximation.

## Exact pulse deconvolution

Let E inject x perturbations into the full state and P project onto x, so PE=I. The response to an initial x perturbation with y=0 is R_j=P J^j E. R_0=I and R_1=A. For independent basis pulses with known amplitude the R_j are local response derivatives; for a linear model and mean-zero random pulse p of nonsingular covariance Sigma independent of other drivers and initial noise, R_j=E[x_j p^T] Sigma^{-1} (after removal of known means; any remaining additive term must be uncorrelated with p). Randomization identifies total interventional responses, not the internal realization.

Use a formal power series variable w (not a time coordinate). Block elimination of I-wJ yields

R(w)=sum_{j>=0} R_j w^j=[I-w A-w^2 K(w)]^{-1},
K(w)=sum_{j>=0} K_j w^j=B(I-wD)^{-1}C.

Because R_0=I, formal series inversion is unique, so A and every K_j can be identified from x-only interventions; no hidden-state measurements are necessary under these assumptions. In particular K_0=R_2-A^2. A diagonal A alone does not establish the uncoupled null: an off-diagonal K_0 gives delayed cross-capability effects even when the immediate cross-derivative vanishes. More generally off-diagonal R_j rejects the coordinate-separable fixed-driver null under a selective intervention and exclusion restriction. It does not distinguish direct from indirect coupling or prove mixed nonlinear interaction; the latter requires link-scale factorial interventions. A null result only constrains measured directions and precision.

Proof of finite reconstruction: put S_0=I, S_n=-sum_{j=1}^n R_j S_{n-j}. Then R(w)S(w)=I. A=-S_1 and K_j=-S_{j+2}. The recurrence uses only observations through lag j+2, not future held-out observations. For the bounded example x_1'=tanh(a x_1), x_2'=tanh(a x_2+b y), y'=tanh(d y+c x_1), the x-only immediate Jacobian is aI, while the two-step off-diagonal response is bc. It is therefore possible to miss real mediated interactions with a one-step factorial or Jacobian test even in a perfectly randomized experiment. At fixed driver and equilibrium the full Jacobian governs local stability; along nonstationary paths use tangent products instead.

## Quantitative memory identifiability from noisy pulses

Fix horizon L>=2. Let T be the (L+1)-by-(L+1) lower triangular block Toeplitz matrix with (i,j) block R_{i-j} for i>=j, zero otherwise. Its inverse is the Toeplitz matrix of S_0,...,S_L (coefficient convolution). Suppose the pulse-response estimate has exact Rhat_0=I and deterministic operator norm errors ||Rhat_j-R_j||<=eps_j. The difference of Toeplitz matrices satisfies ||That-T||<=epsilon=sum_{j=1}^L eps_j by decomposing into shifted block-diagonal operators (each shift has norm <=1). Let tau=||That^{-1}||. If tau epsilon<1, the Neumann series and inverse difference identity imply

||That^{-1}-T^{-1}|| <= tau^2 epsilon/(1-tau epsilon)=delta.

Every block difference is bounded by delta because extracting a block uses norm-one injection/projection. Consequently each recovered K_j through j=L-2 has operator norm error <=delta. This is a data-dependent sufficient bound, not a probability interval; large inverse norm can make it vacuous. A true nonlinear experiment must include finite-amplitude Taylor error, noise, reset mismatch and driver control error in justified eps_j. The inverse formal power series does not require stability, but the numerical bound needs the stated small error condition.

Construct block Hankel H_{p,q}=[K_{i+j}]_{0<=i<p,0<=j<q}, p+q<=L. Its factorization is O_p R_q with rows B D^i and columns D^j C. Hence rank<=hidden state dimension. Conversely the supremum of finite block Hankel ranks is the minimal exact recurrent realization order of this kernel (classical realization theory). Brief constructive proof: the infinite columns (including input coordinate columns) span a finite-dimensional vector space of dimension r=rank(H); the shift down one block maps each column to the next indexed column, hence preserves the span, defines a linear D_r; take C_r as first input columns and B_r as first-block evaluation. Then K_j=B_r D_r^j C_r. This realizes the entire kernel with r states. It is not a parameter-count lower bound for an LLM; it is a local, linear, specified-intervention input/output lower bound for additional recurrent memory beyond x.

For finite measurements ||Hhat-H||<=sqrt(pq) delta (block Cauchy-Schwarz), so Weyl's singular-value inequality proves:

sigma_{r+1}(Hhat)>sqrt(pq) delta => no exact r-state linear recurrent memory realization of these measured channels.

This bound is in addition to observable state dimension and conditional on the assumed x actuation and measurement. One cannot infer the full-system dimension from arbitrary benchmark trajectories. If hidden initial states cannot be reset, the additional autonomous output B D^t y_0 may require more modes not reachable from x. If only some observed coordinates are actuated or measured, R_0 may not be square/invertible and the deconvolution fails; ordinary partial-observation realization or extra interventions are then needed. No claim of novel realization theory: the contribution here is the explicit deconvolution and finite uncertainty bridge applied to the project's capability-coupling null.

## Falsifiable design

1. At a fixed operating condition, randomize independently signed, calibrated capability perturbations (with sham intervention, unchanged external driver and independent repeated trials). Test the cross-response at multiple delays, not just one step. If a validated fixed-driver own-history null predicts zero cross-response and the bounded error interval excludes zero, reject that null. An intervention directly changing both capabilities violates the exclusion assumption; audit it.
2. Recover the kernel from responses and choose candidate orders using independent validation interventions, not transition targets. Test full-rank versus low-rank recurrent realizations on held-out inputs and unseen coupling conditions. For a justified local equilibrium, use the unit-circle stability margin from preceding milestones; preserve nonstable modes and normal-form terms, not only memory rank.
3. A low-rank kernel gives no guarantee of actual compute savings. Deploy a separately trained smaller architecture, measure inference cost and held-out capability performance using the same prompts/decoding and budget, and compare conventional compression and matched sham controls. This experiment is not yet performed.

Classical context: Ho and Kalman, *Effective construction of linear state-variable models from input/output functions* (1966), and standard realization theory. No machine-checked proof or LLM intervention measurements in this note.
