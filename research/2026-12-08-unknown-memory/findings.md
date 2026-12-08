# 2026-12-08 — Unknown memory persistence and the observable order of nonlinear feedback

Parent defdfcf68f1860c9fd88f87e0975bca041101d76 (draft PR #8; 575 commits at inspection). Protocol 455e9c8425720e1ea49c97cd5a9258c590740755 and source 1b21d58cfca61b17993fbce82de7573d16ee9036 committed before scoring. No paid compute. This is a constructed-system identification study, not a new LLM training or architecture experiment.

## 1. Unknown persistence: exact identification and its failure modes

Continue cubic-memory: x'=x+x(1-x²)(mu+a x²+b y), y'=rho y+(1-rho)x², 0<rho<1, |a|,|b|<=.2, |mu|<=.05. The box [-1,1] x [0,1] is invariant by the prior monotone envelope proof. At mu=0, initialize x0=delta, y0=0; by symmetry the opposite signed pulse negates x and leaves y unchanged. At each fixed finite t,
x_t=delta+q_t delta³+O(delta⁵), q_t=(a+b)t-b(1-rho^t)/(1-rho).
At a frozen origin the Jacobian diag(1+mu,rho) has a simple +1 crossing at mu=0. The center manifold y=x²+O(x³) gives effective cubic c=a+b, so under the stated symmetry and crossing hypotheses c<0 is a local supercritical pitchfork and c>0 subcritical; c=0 is degenerate. This is not an inference from arbitrary score trajectories.

For integer stride k>=1 let R=rho^k, D0=q_(2k)-2q_k, D1=q_(3k)-2q_(2k)+q_k. Then
D0=b(1-R)²/(1-rho), D1=R D0.
If b !=0, the three delayed cubic coefficients identify
R=D1/D0, rho=R^(1/k), c=(q_k+D0/(1-R))/k, b=D0(1-rho)/(1-R)², a=c-b.
With b=0 the observable cubic is exactly linear in t and rho is structurally unidentifiable. With b!=0 but rho approaching 1, D0 approaches b k²(1-rho) for fixed k; the ratio is ill-conditioned. More generally two nonzero-delay measurements alone give two linear equations for a,b at any chosen rho with invertible design and therefore cannot generically identify all three unknowns (parameter boundaries and degenerate cases may restrict possibilities). Three delays suffice in this family at the exact cubic level, not for arbitrary nonlinear systems. These are ordinary exponential fitting identities.

For measured q_t with intervals Q_t, propagate intervals D0=Q_2k-2Q_k, D1=Q_3k-2Q_2k+Q_k. If D0 excludes zero, intersect D1/D0 with [.2^k,.98^k]; otherwise use the prior interval. Calculate C_k=(Q_k+D0/(1-R_interval))/k and intersect all four C_k; similarly intersect rho intervals after taking kth roots. All true coefficients remain enclosed in exact arithmetic. The known-rho comparator uses identical measurements and remainder bounds but the true R. No statistical confidence interpretation: these are outer feasible intervals, potentially loose because shared measurements are treated independently. Point midpoints are not optimal estimators; a joint feasible-set fit or clipping to the known coefficient box could improve them, but neither was used in this frozen protocol.

The prior finite-amplitude bound is adapted to unknown rho: replace Y' and V' by max(Y,X²) and max(V,U(X+delta)), respectively. This follows from convex-combination recurrences with weights in [0,1]; the other recurrences are unchanged. Thus W_t encloses |x_t-delta-q_t delta³| uniformly in rho, and each signed pair with scalar noise bounded by eta gives q error <=(W_t+eta)/delta³. Signs are issued only when the interval excludes zero. A high-frequency delay is not automatically best: longer delays separate slow poles but accumulate larger nonlinear remainder. All guarantees assume the stated family, exact equilibrium, initial hidden state zero, known pulse amplitude, no driver drift, correct observation model and prior bounds. Floating-point evaluation is not outward-rounded certification.

## 2. Nonlinear memory order and compactification

Generalize to m hidden scalar modes y_j'=rho_j y_j+(1-rho_j)x² and x'=x+x(1-x²)(mu+a x²+sum_j b_j y_j); assume |mu|+|a|+sum|b_j|<=.5 for boundedness (r+.5r(1-r²) increasing and <=1 for 0<=r<=1), and distinct rho_j in (0,1). Then c=a+sum b_j and
q_t=c t-sum_j b_j(1-rho_j^t)/(1-rho_j),
d_t=q_(t+2)-2q_(t+1)+q_t=sum_j b_j(1-rho_j)rho_j^t.
For distinct active poles (b_j!=0), the m-by-m Hankel H=(d_(i+j))_(i,j=0,...,m-1) factors V diag(b_j(1-rho_j)) V^T with V_(ij)=rho_j^i. Vandermonde invertibility implies rank m, even with signed residues. Any fixed linear memory realization d_t=C A^t B in r dimensions factors its Hankel as an observability matrix times a reachability matrix, hence r>=m for exact reproduction; the diagonal realization attains m. Repeated poles combine and may cancel. The required Hankel uses d0 through d_(2m-2), thus q0 through q_(2m); this rank test does not itself identify all unknown poles or provide an upper bound on arbitrary hidden state count. A general unknown-order identification needs more observations/model assumptions. If each q_t has error e_t, entrywise Hankel error bounds are e_(i+j)+2e_(i+j+1)+e_(i+j+2); their Frobenius norm bounds the spectral error. By singular value perturbation, every measured singular value strictly exceeding this bound certifies a nonzero true singular value and hence a lower bound on linear memory order. This standard realization argument is analytical here, not numerically evaluated in this milestone.

The result explains why a scalar normal form can preserve equilibrium cubic criticality but fail delayed response fidelity. It is a lower bound on fixed linear realizations of the prepared-pulse cubic difference sequence, NOT a universal lower bound for nonlinear models, LLM width, parameter count, or computation. Exact projection still requires equality of future projected dynamics on fibers; an equilibrium Jacobian quotient alone does not guarantee this. Retaining multiple decay modes is justified only if response fidelity at relevant timescales requires them. A falsifiable student comparison matches independently deployable architectures on held-out selective pulse histories, normal-form response, conventional task scores and measured latency/energy/memory; charge acquisition, calibration, teacher and replay costs separately. Compare logit/Jacobian distillation, ordinary pruning, scratch and same-budget recurrent memory. No such architecture comparison was executed here.

## 3. Results

6 parameter pairs x 4 persistence values x 4 amplitudes x 3 noise levels x 24 deterministic replicates = 6,912 experiments, each with nine distinct delay pairs (124,416 scalar measurements). 4,608 nonzero-c cases and 4,608 nonzero-b cases (not identical subsets). Zero numerical inclusion violations, zero empty intervals and zero wrong issued signs at comparison tolerance 1e-10. The four-stride intersection certified 1,026/4,608 nonzero-c cases (22.27%); known-rho oracle 2,207/4,608 (47.89%). Individual stride counts 423,819,723,671. Unguarded naive q_(3k)/(3k) signs were wrong on 1,833,1,285,1,222,684 nonzero-c cases, respectively. These do not abstain and are not directly comparable to certificate accuracy.

| Noise | delta | unknown-rho cert /384 | known-rho cert /384 |
|---|---:|---:|---:|
|1e-8|.02|336|384|
|1e-8|.04|208|384|
|1e-8|.08|96|288|
|1e-8|.12|48|192|
|1e-6|.02|50|232|
|1e-6|.04|144|290|
|1e-6|.08|96|245|
|1e-6|.12|48|192|
|1e-4|all four|0 each|0 each|

The strongest failure: at eta=1e-4 no effective-cubic sign is certified even with known rho by this bound and design. At eta=1e-6 the unknown-rho interval midpoint MAE at delta=.04 is .09554 versus .00268 for known-rho. At eta=1e-8, delta=.02, mean interval-midpoint error is .01372 versus .0002834. Unknown persistence causes large loss of power; optimizing amplitude matters. At the smallest noise, pooled across amplitudes, the mean combined feasible rho widths for true rho .3,.7,.9,.97 are .35356,.51571,.55323,.63244 respectively (prior width .78; nonzero b only). At eta=1e-4 every rho interval retains the full prior. Across nonzero b, combined rho interval narrows the prior on 1,085/4,608 cases. These are constructed seeded trials, not independent population evidence or a calibrated uncertainty distribution. The experiment does not test recovery of b itself or multiple poles.

![Actual computed sign coverage](summary.svg)
![Actual computed persistence uncertainty](rho.svg)

## 4. Empirical identification and acquisition

The common-driver null for observed signed states at fixed driver u is x_i'=f_i(x_i,u) or continuous dx_i/dt=x_i(1-x_i)f_i(x_i,u) with locally Lipschitz bounded coefficients on [0,1]^n. The coupled alternative allows other coordinates and products. In the constructed map b=0 isolates the y-to-x directed edge only, not the full separable null because y is driven by x. Selective perturbations at matched own state, history and driver under the full null cannot change the other-coordinate trajectory; the contrast requires intervention selectivity, no induced latent driver change and independent randomized sham comparisons. A mixed finite-amplitude response can expose feedback absent from equilibrium Jacobians; time-varying training curves alone cannot establish a fixed-point Jacobian or bifurcation. For nonautonomous flows use ordered variational products, not instantaneous spectra.

The independent GLUE held-corpus results at 5df1ec1055426f53e861b34ab8e33e4bd68558aa remain negative: nonlinear MSE .000611795, common .000487541, persistence .000345101; historical drift wins event scoring (see original findings and descriptive uncertainty). No re-tuning on these known test outcomes. Michaelov, Levy and Bergen's NeurIPS 2025 behavioral-phases repository https://github.com/jmichaelov/lm-behavioral-phases was fetched this run. It documents 18 Parc models (six seeds per Pythia, Mamba, RWKV architecture), matched OpenWebText training, and ten checkpoint times used in analysis. Numerical model outputs and eval scores are external to GitHub: https://osf.io/4cfve/overview?view_only=71684a677bf240d5a09ec49363f1385d. Both OSF overview and API file listing https://api.osf.io/v2/nodes/4cfve/files/osfstorage/ were inaccessible in retrieval, so no raw panel verified or scored. This would be valuable for held-architecture, chronological forecasts if the task scores are aligned; document actual coverage before fitting. Behavioral phase metrics are not causal capability interventions. No new empirical forecasting scores, LLM bifurcation, causal capability coupling, or architectural superiority established.

## 5. Reproduction

Committed source was refetched and executed twice with exact JSON equality; all 12 trial archives, summary JSON and both SVGs refetched at c7fead9bf1c009471b92dbaad2e4690f9ad6fec1 and matched regenerated text exactly. CLI: node run.cjs in this directory. Standalone Node filesystem execution and visual rendering not separately tested. No interval arithmetic or proof-assistant formalization. The researcher chose the parameter pairs, persistence prior, amplitudes, strides and uniform noise bounds before scoring. Next priority: use joint feasible intervals and independently excited hidden states rather than merely denser passive observation; validate rank-based order detection on multi-pole systems and acquire fresh architecture-held-out data. No paid compute.
