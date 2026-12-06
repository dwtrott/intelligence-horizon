# 2026-12-06 — Fifth-order criticality and signed trained recurrent networks

Parent 73e564dfa65e949c7d8dd0f3adc772442ba5e461; frozen protocol b4aec2c8d042e917c278deeacc2ead7ccaa4a385. CPU only, no paid compute.

## 1. Equilibrium reduction beyond the cubic coefficient

Let F_g(x)=tanh(g W x) coordinatewise, W real with simple eigenvalue 1 and all other eigenvalues of modulus <1. The cube is invariant. Let Wv=v, w^T W=w^T, w^T v=1, P=I-vw^T, K=ker(w^T). The origin is a fixed point at all gains; its Jacobian is gW and its spectral radius is g for g>=0. For equilibrium calculations, write x=sv+y, y in K. At g=1 the transverse fixed point equation is y=P F_1(sv+y). I-W restricted to K is invertible. The implicit function theorem and odd symmetry give an analytic solution y(s)=h s^3+O(s^5), where

    h=-(I-W|K)^(-1) P(v elementwise cubed)/3.

The notation means the inverse of I_K-W|K. Expand tanh(t)=t-t^3/3+2t^5/15+O(t^7). Since w^T W y=0, the scalar equilibrium residual is

    f(s)=w^T F_1(sv+y(s))-s = -c s^3+q s^5+O(s^7),
    c=w^T(v^3)/3,
    q=2 w^T(v^5)/15 - w^T(v^2 elementwise multiplied by W h).

A rank-one straight dual lift x=vs preserves c, but generally not q: it drops the transverse feedback term. A curved lift x=vs+h s^3 preserves both, since its difference from the exact transverse solution is O(s^5) in K, whose linear contribution is annihilated by w^T W and whose first nonlinear contribution is O(s^7). This is a Lyapunov-Schmidt equilibrium residual, NOT the fifth-order coefficient of the dynamical center-manifold map in general. It is not an exact finite-time closure. This classical reduction applied to our compactification question does not constitute a new general bifurcation theorem.

Counterexample: v=(1,2), w=(4/3,-1/6), W=-(4/5)I+(9/5)vw^T=[[1.6,-.3],[4.8,-1.4]]. Spectrum 1,-.8; c=0; w^T v^5=-4; h=-v^3/[3(1+.8)]. Straight dual q=-8/15; full q=8/135. At variable g near 1, the transverse implicit solution remains odd with leading cubic correction smooth in g, and the cubic coefficient is identically zero (g^3 c=0). The scalar residual divided by s is (g-1)+q s^4+O(|g-1|s^4+s^6). Thus by IFT in gain, nonzero local equilibrium branches satisfy g-1=-q s^4+O(s^6). Their sides are reversed by the straight dual quotient even though the threshold and cubic coefficient agree exactly. This is a degenerate pitchfork equilibrium-branch counterexample, not a global hysteresis assertion. No fifth-order dynamical stability conclusion is needed. A perturbation of c can change the branch regime, so this is not generic. Numerical transverse solves at s=.01,.02,.04,.08 give full residual/s^5 approximately .0592267,.0591291,.0587380,.0571649; straight dual -.5332254,-.5329019,-.5316110,-.5264999. Reproduce this supplementary check with Python:

```python
import numpy as np
from scipy.optimize import root
v=np.array([1.,2.]); w=np.array([4/3,-1/6]); a=-.8
W=a*np.eye(2)+(1-a)*np.outer(v,w); P=np.eye(2)-np.outer(v,w)
h=-v**3/(3*(1-a))
for s in [.01,.02,.04,.08]:
 y=root(lambda y:P@np.tanh(W@(s*v+y))-y,h*s**3,tol=1e-11).x
 print(s,(w@np.tanh(W@(s*v+y))-s)/s**5,(w@np.tanh(s*v)-s)/s**5)
```

## 2. Unconstrained signed networks: eligibility is a result

Trained all 12 width-8 unconstrained signed tanh recurrent classifiers on sklearn Wine (178 real examples, 13 features treated as a computational sequence; not longitudinal measurements). Seeds 71–82, 106/36/36 stratified split, train-only standardization, 100 full-batch Adam updates and validation-selected checkpoint. Average test accuracy .921296. Seven networks had a positive real dominant eigenvalue with relative modulus gap >=.03; two had a negative real dominant eigenvalue; three had dominant complex-conjugate pairs. No replacement seeds. The latter five are not covered by the pitchfork theorem, and the possible flip/Neimark-Sacker transitions are not analyzed here. For the seven eligible networks, divide W by the positive dominant eigenvalue and remove original input and bias, thus construct F_g. All seven c>0 (so none reproduced the degenerate or subcritical example). Orthogonal c differs from true c in all seven; straight dual q differs in all seven. Left/right eigenvector conditioning ||w|| with unit v ranges 1.084–1.400.

35 transverse solves at g=1, maximum residual 1.29e-17. At s=.08 the mean straight dual equilibrium residual error was 5.11047e-9 vs 7.91943e-12 for curved lift, about 645x smaller. Doubling s from .04 to .08 multiplies straight dual error by 31.92 and curved-lift error by 127.68, consistent with fifth- and seventh-order error respectively. Smallest amplitudes reach floating-point cancellation; no verified interval arithmetic. This is numerical verification of local expansions, not observed architecture compression or a complete equilibrium branch sweep. The curved lift still evaluates eight nonlinear units and requires h; reduced scalar state is not a parameter/MAC guarantee.

## 3. Measurement-only threshold identification (exploratory addition)

At zero and gain 1, take centered coordinate pulses, simulate independent uniform bounded component measurement noise, estimate J by differences and critical gain by reciprocal estimated spectral radius. The algorithm receives pulses and measured outputs, not exact W; the oracle normalization and true threshold are known to the evaluator. Eligibility uses exact W, so this is not a blinded selection experiment. Nine noise/dose conditions x 30 draws x 7 networks = 1,890 estimated thresholds; four withheld test gains .95,.99,1.01,1.05 per estimate (7,560 decisions). At noise 1e-4 and dose .005, mean absolute threshold error .0081684; 64 of 840 decisions wrong. At same noise dose .08, MAE .00068363 and zero of 840 wrong. Smaller doses are not always better. These are point estimates, not certificates or confidence intervals. Near the exact threshold, the earlier pseudospectral certificate remains necessary for a rigorous perturbation guarantee, with independent derivative/noise bounds; here the selected test gains avoid equality. No evidence of a naturally occurring classifier or LLM bifurcation.

## 4. Held-out forecasting and uncertainty

Per eligible network and coordinate, derive intervention directions from normalized clean final hidden states of train, validation and test observations. Target tanh(d g W p)/d. Test includes dose .30 outside training range and held-out gains .95 and 1.05. Common comparator polynomial degree <=3 in own state, gain and dose, additive comparator adds separate coordinate terms, mixed adds dose-scaled full degree <=3 polynomial in gain-scaled coordinates. Persistence and training historical mean included. Select ridge only on validation; calibrate absolute-coordinate-increase probabilities with validation logistic regression. All 8,064 distinct scalar responses (7*36*4*8) scored with five methods (40,320 forecasts). The point/event target mutation audit changes test Y by +100 while retaining valid origin features; all predictions and probabilities unchanged. This checks destination leakage, not general benchmark contamination or previously viewed data. All seven teachers individually favor mixed point forecasts over additive.

| method | point MSE | Brier | event log loss |
|---|---:|---:|---:|
| persistence | .215522500 | .217624772 | .622850863 |
| history | .127530207 | .176121808 | .524488736 |
| common | .092858409 | .172323203 | .514969019 |
| additive | 1.572125587e-6 | .040951688 | .160227249 |
| mixed | 1.140172794e-8 | .040961829 | .160251403 |

Mixed point MSE 99.27% lower than additive; paired observation-bootstrap (2000 resamples, keeps seeds, gain/dose and coordinates together) 95% interval for additive-minus-mixed MSE [1.05303e-6,2.15791e-6]. Brier difference interval [-3.82341e-5,1.75919e-5] and log-loss difference [-9.08288e-5,4.24167e-5] span zero. Mixed terms help substantially for this known tanh response family (feature specification matches its Taylor structure), not event prediction. The common-driver structural null F_i(x,u)=f_i(x_i,u) would imply invariance of i to calibrated selective offsets in j with u and other state fixed; this forecasting experiment uses dense directions and trained hidden states, not independently validated semantic capabilities. Observational forecasting does not establish causation. The actual gain-crossing decisions in section 3 are distinct from the magnitude event here.

## 5. Context, reproducibility and boundaries

The projection insight relates to established sensitivity-aware reduction; see Otto, Padovan and Rowley, Model Reduction for Nonlinear Systems by Balanced Truncation of State and Gradient Covariance (2023), https://doi.org/10.1137/22M1513228 . This study concerns local equilibrium residuals rather than that method. Our new prediction is that preserving transverse cubic feedback matters particularly when the cubic normal form is small or zero; test on independently trained near-degenerate networks rather than claiming this occurs generally. The next step should study the excluded negative/complex spectra, and prioritize measured semantic state interventions and fresh replicated longitudinal LLM benchmarks over repeated small classifier demonstrations. To establish architectural superiority compare independently operating parent and student at identical task rules, total measured inference cost including any ensemble/search, and report task accuracy and critical response fidelity separately.

Two completed standalone runs produced identical full results.json SHA256 bf787eb732ea3c2a09a5c24fc78eba3e6f454b7a114736180aebbb7df3b45a70. Initial run failed at JSON serialization of numpy int64; corrected to int, no scientific changes. Executed source git blob 1d492d94539cab9e8e3f6ed3497162ec5eafeb1b matches committed and refetched blob. Local Matplotlib PNG inspected. Repository aggregate.json transcribes actual full-precision aggregates, all seed eligibility and coefficients, bootstrap intervals, threshold means and curves; summary.svg rendered from refetched data (not separately visually inspected). Full local JSON includes recurrent weights, per-example grouped losses and all threshold trials, not full trained classifier state or individual forecasts; full JSON not uploaded to GitHub due to connector text-transfer constraints. Source regenerates it. No new independent measured LLM panel, no matched-budget student training, no real latency comparison. Protocol selected by researcher, exploratory threshold and degenerate example added after freezing; reuse of Wine split makes this a follow-up rather than independent corpus evidence. No paid compute.
