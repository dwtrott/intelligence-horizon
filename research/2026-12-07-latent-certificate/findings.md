# 2026-12-07 — Offline-compiled compactification certificates

Parent b266bf058d9f87f31df936537b1f073bd1a83cbd (draft PR #8). Frozen protocol 7348e43bcad3e93c1c6a22651bb34967d953bf17; source c26d7c14a45dc65c43d50f0b4aaf39172ebf6ec7. No new fitting, no paid compute. This extends the preceding trajectory-tube study, which required a reference polynomial and its Jacobian on every prediction step; such a certificate can consume more resources than the model reduction saves.

## 1. Cheap dense-space majorant

Let F be the dense real cubic center map, G(z)=(lambda+g |z|²)z the sparse cubic map and H(z)=z+h(z) the nonlinear cubic decoder. The residual E(z)=F(H(z))-H(G(z)) is a polynomial of degree at most 9 in z and conjugate(z). Write D(r)=sum_d c_d r^d, where c_d is the sum of absolute coefficients of degree d in E; ||E(z)||<=D(|z|). Likewise let M(r) bound ||H(z)|| by absolute coefficient sums. For the real polynomial F=sum A_ij u^i v^j, K(r)=||DF(0)||+sum_{i+j>=2}(i+j)||A_ij|| r^(i+j-1) bounds its derivative on the ball of radius r by the product rule. If e_t<=m=.01 and r_t=||z_t||, then

e_(t+1) <= K(M(r_t)+m)e_t + D(r_t).

With e_0=0 this yields a conditional forward bound without evaluating F, DF or H online. The coefficient sums are computed offline. Use the prior .05 invariant sparse disk; stop before a bound exceeds the tolerance. This is conservative and not necessarily tighter than the earlier complex-coordinate uniform bound because the polynomial basis and majorants differ.

## 2. Inverse-chart certificate

Let Q(R)=sup_{||z||<=R}||Dh(z)||, bounded by sum_{d>=2} d ||h_d||_coeff R^(d-1). Suppose Q(R)<1. H is injective on the disk since ||H(v)-H(w)|| >= (1-Q)||v-w|| by the mean-value bound on h. For v in the disk and epsilon>=0, if the closed ball of radius epsilon/(1-Q) centered at v lies within the disk, every target at distance <=epsilon from H(v) has a preimage in that ball. Indeed solve w=target-h(w); the map sends the ball into itself and is a contraction. Nested admissible disks share the same unique inverse branch. This proves local inverse existence, not merely a derivative approximation.

In an orthonormal radial/tangent frame, DG at squared radius s has columns lambda+3gs and i(lambda+gs), up to a common rotation. Let k(s) be this real matrix's spectral norm. The matrix is affine in s, so k is convex. For 0<=s<=R²,

k(s) <= |lambda| + [(k(R²)-|lambda|)/R²]_+ s.

This gives a cheap Lipschitz bound L(r) on the disk of radius r<=R. The positive-part is conservative if the chord slopes downward. Define D_R(r)=sum_{d<=3} c_d R^d + r^4 sum_{d>=4} c_d R^(d-4) for r<=R; this bounds D(r) and avoids ignoring floating-point residuals of degrees below four.

Induction: assume x_t=H(w_t), ||w_t-z_t||<=b_t, r=||z_t||+b_t<=R. Then ||G(w_t)-G(z_t)||<=L(r)b_t. Moreover ||F(H(w_t))-H(G(w_t))||<=D_R(r). If

b_(t+1)=L(r)b_t+D_R(r)/(1-Q(R)),
||G(z_t)||+b_(t+1)<=R,

the inverse-ball result applied around G(w_t) guarantees a preimage w_(t+1) of the dense next state, with ||w_(t+1)-z_(t+1)||<=b_(t+1). Dense-space error is at most (1+Q(||z_(t+1)||+b_(t+1))) b_(t+1). Select the smallest valid b_(t+1) across precomputed nested charts; stop if none or dense bound exceeds .01. The proof uses no dense reference trajectory outcomes. At an exact radius zero the low-degree constant is a conservative floor; no cancellation assumption. The guard is local and conditional; lack of a Q<1 chart is not proof of noninvertibility.

Offline scheduling consequence (analytical, not separately executed): within a trapping disk on which the scalar sparse radius update is increasing, both r_t and the bound recurrences are monotone in initial radius and initial error. If a chart is valid for a larger radius/bound it is valid for smaller values and its next bound is no larger. Choosing the minimum valid candidate preserves this ordering, as does the positive-coefficient dense readout bound. Thus an exact-arithmetic precomputed boundary-radius horizon suffices for all smaller initial radii and all phases, subject to the stated trapping and initial encoding assumptions. This can eliminate the online chart search, not merely the reference evaluation. For actual deployment use outward-rounded envelopes and account for roundoff and encoding error; this milestone uses floating point. Switching back to F after a certificate expires cannot erase accumulated error: propagate the carried bound or obtain a genuinely independent accurate state. Replaying the entire dense trajectory to reset would remove the intended savings.

## 3. Executed numerical verification

Eight maps (teacher/learned, offsets 0,.000025,.0001,.0004), four initial radii, 16 deterministic phases, 200 paired updates = 512 trajectories/102400 updates. Inputs and old comparator rows fetched from parent. Both new methods use only sparse orbit and offline reference coefficients; dense orbit used only for scoring. No reset. All eight systems admit seven grid charts through R=.035, none at .04 or above using this sufficient Q condition. At .035 teacher critical Q=.9382784, explaining the amplification by 1/(1-Q).

| Method | Full 200-step coverage | Valid checks |
|---|---:|---:|
| Prior uniform | 128/512 | 40016 |
| Prior local scalar | 384/512 | 84323 |
| Prior signed tangent | 410/512 | 95537 |
| Cheap dense majorant | 224/512 | 58480 |
| Inverse chart | 256/512 | 55856 |

Zero new numerical bound violations at tolerance 1e-12. Cheap dense longer/equal/shorter than uniform on 160/128/224; inverse chart vs cheap dense 32/224/256; inverse vs signed 0/256/256. More full-horizon coverage does not imply dominance at every radius or total number of checks.

Teacher critical median valid horizons:

| Initial radius | Uniform | Signed tangent | Cheap dense | Inverse chart |
|---|---:|---:|---:|---:|
| .005 | 200 | 200 | 200 | 200 |
| .01 | 200 | 200 | 200 | 200 |
| .025 | 74 | 200 | 49 | 36 |
| .05 | 11 | 162.5 | 8 | 0 |

At R=.005 and 200 steps max inverse bound 7.00568e-6 vs cheap dense 1.02531e-4, actual 4.80301e-7. At R=.01, max inverse bound .000192054 vs cheap dense .00839552, actual .00000811102; both cover all 16 phases. Inverse bound is 43.71x tighter than cheap dense but 23.65x looser than prior signed tangent .000008119747. At R=.025 inverse is worse than both comparators; at .05 no admissible inverse chart. These are strong negative results for wide-domain fidelity. Zero in inactive stats means no valid phase, not zero observed error.

![Executed median horizons](summary.svg)

## 4. Cost and implications

The online certificate avoids evaluating F, DF, or H on every step, but the chart search itself uses arithmetic, comparisons, norms and division; it is not established faster than dense inference. Offline precomputing radius-dependent valid schedules is an attractive next step, but requires storage and calibrated rounding guarantees; the runtime can then charge a radius check, step counter, sparse updates, decoding, and any fallback. Distinguish model state dimension, offline certification storage, end-to-end inference cost and learning cost. No latency, energy or measured architecture superiority result. The comparison is dense center cubic vs sparse decoded, not the full 3-state physical map or an LLM.

For general bounded capability models, dx_i/dt=x_i(1-x_i)[f_i(x_i,u)+c_i(x,u)] gives cube invariance under local Lipschitz uniqueness, null c_i=0. Fixed-driver interior equilibrium off-diagonal Jacobian terms vanish under the coordinate-separable null. Independent driver histories and selective signed interventions at matched own state and driver distinguish specified null from feedback, only with justified exclusion of latent driver changes. At non-equilibrium use ordered variational products, not frozen eigenvalues. A deterministic projected error certificate plus a threshold margin bound controls transition misclassification on a matched orbit but does not prove causality or empirical criticality. Prospective test: hold out entire seeds and driver/intervention families, predeclare point/event metrics, calibrate separately, compare flexible measured-driver+own-history, persistence and historical mean; quantify uncertainty at independent-run rather than checkpoint level. Compare reduced architectures to dense, conventional pruning, and same-size scratch at matched measured inference budget and full training lifecycle cost. A prediction is that amortized certificate schedules can improve response fidelity per inference operation when internal updates outnumber readouts, but this can fail at large radii, near inverse-chart singularity, or under frequent interventions.

## 5. Empirical acquisition

New candidate: https://huggingface.co/datasets/jhyuckkim/fast-feedback-benchmark documents 117 Marin training histories (1,628,996 rows) with Paloma evaluation snapshots and 26 variation families; the DataDecide portion is a mirror of already-used source, RegMix final-only. Marin optimizer ladders and learning-rate/token covariates offer a possible independent panel for domain-loss proxies, not independently intervenable semantic capabilities. Raw parquet listing and manifest were inaccessible via retrieval (tree/main/marin_wandb and resolve/main/marin_wandb/manifest.json). Must inspect actual domain columns, missingness, provenance and independent seeds before freezing a new split; no new real forecasts or raw scores acquired. Prior negative Pythia/BLiMP results remain unchanged.

## 6. Reproduction and limitations

Two executions from immutable fetched source and inputs produced identical JSON and SVG. Refetch at 59ba81ffb6a108e373c8ddc19ae5d19a387c3a02 reproduced both byte-for-byte; audit.json lists file blobs. No standalone Node CLI or rendered SVG check. Mathematical inequalities hold in exact arithmetic; no outward rounding or parameter-uncertainty certificate, and archived coefficients themselves are floating-point. Chosen charts, margin, phases, horizon and cost proxies are researcher decisions. Deterministic phases are not population replicates. No claims about empirical LLM bifurcation, causal semantic coupling, or actual architectural compression. Next: use a tighter inverse-Jacobian chart estimate or patchwise charts, and verify offline scheduling with conservative radius bins and measured end-to-end cost; prioritize acquisition of independent Marin data.