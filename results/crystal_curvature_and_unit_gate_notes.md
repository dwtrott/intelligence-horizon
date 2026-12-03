# CrystalCoder score-unit gate and bounded-curvature minimax extension (2026-12-03 UTC)

## Attempted fresh-family benchmark test (no fitted result)

Frozen exploratory checkpoint-order protocol abe39e8cf7b2ad2a47ab9015bfe785282a5295c7, implementation 4a974c00644a3aa19bfbccb1f94c4fd1c86c0eb6, workflow 966f06bb64fc157fbe072f59913025edf59128e1. Existing exact 66-coordinate panel, 36 train/23 test, no change. Target GSM8K 5 shot, candidate ARC-E/HellaSwag 0 shot precursors. All transformations and scaling fit on training origins, no realized destination horizon feature. Public repository verified; standard CPU Actions only.

[Actions run 47049876514](https://github.com/dwtrott/intelligence-horizon/actions/runs/47049876514), job 144058822854, setup and dependency install succeeded, acquire step failed at line 24 of script with ValueError: nonprobability. No score panel, model fit, or artifact was produced. A percentage-scale log is plausible but not verified for the exact three historical metric keys. Do not simply rescale by inspecting score magnitude or silently mix units. The pinned [upstream metrics README](https://github.com/LLM360/Analysis360/blob/efe4ec32b3c939bd54faaa8493fcfae8d9146902/analysis/metrics/README.md) identifies the exact shot-count reports but does not document their numeric units. Direct report retrieval failed. Next gate: establish each metric's historical unit from source or explicit dashboard axis/metadata, then commit a per-key unit conversion before scoring, preserve original raw values and frozen split. Loss mapping and historical real-time availability remain unverified; even a successful proxy pilot is not a full test. No new held-out log loss, calibration, independent-family advantage, or emergence claim. The PR has accumulated many workflows; a change can retrigger prior workflows through path filters because they remain part of the PR diff. Future experiments should avoid additional unnecessary workflow changes and reuse archived artifacts.

## Bounded curvature theorem

Let q(t)=b0+b1*t+b2*t^2/2 with |b2|<=K and observations y_i=q(t_i)+e_i, |e_i|<=epsilon>0. For the target q(h)-q(0), let X have columns (1,t,t^2/2) and m=(0,h,h^2/2). For at least two distinct observation times, the exact minimax absolute-error radius over this quadratic class (all estimators, no probability-range constraint) is

R*(epsilon,K)=min_{w: (X^T w)_{0:2}=m_{0:2}} [epsilon ||w||_1 + K |m_2-(X^T w)_2|].

Upper bound: the linear estimator w^T y has error (X^T w-m)^T b + w^T e. The intercept/slope constraints cancel arbitrary b0,b1; the independent bounded errors and bounded curvature give the displayed worst-case radius. Lower bound: LP duality gives max_{||X b||_infty<=epsilon, |b2|<=K} m^T b. At y=0, both b and -b are feasible with opposite errors and opposite target values; every estimator has error at least the dual optimum on one of the two possibilities. Thus exact minimax, not merely a linear-estimator bound. At K=0 the radius equals 2 epsilon h/(max t-min t), attained by endpoint differencing. The optimal radius is nondecreasing and concave in K as an infimum of affine functions with nonnegative slopes; unrestricted curvature recovers the previous exact-quadratic minimax result. This is classical optimal recovery/LP duality applied to the project geometry, not a claim of a new general mathematical theorem.

Executed on all 59 frozen Phase 2 pairs using prior geometry JSON SHA256 e0de8dc165b79c5a90bc07ae413e9cd06d16377992cbe0b8e4c40896a4a37b75. Unit 3000 steps. K/epsilon is a dimensionless numerical scenario in these normalized coordinates, not estimated from scores. Solve 472 primal-dual pairs and 59 unrestricted primal LPs. Actual destination h used only in retrospective geometry diagnostic. No benchmark scores involved.

| K/epsilon | Train max R*/epsilon | Test max R*/epsilon | Test median R*/epsilon |
|---:|---:|---:|---:|
|0|1.5|3|1|
|.05|2.025|4.5|1.3|
|.1|2.55|6|1.6|
|.25|4.125|10.5|2.5|
|.5|6.5|17.5|3.8333333333|
|1|10.5|30|6|
|2|10.5|30|6|
|4|10.5|30|6|

At K/epsilon=0.5 the worst-case held-out radius is 17.5 epsilon rather than unrestricted 30 epsilon; at ratio 2 all 23 returned test optimizers reproduce quadratic change exactly. Count depends on LP tie selection, not uniqueness. Max primal/dual gap 1.9539925233402755e-14; max constraint error 4.884981308350689e-15. Two local executions byte-identical, output SHA256 17fa07c0acbcc7bae5196166ac0675334fd33afb07018d42a814c09b4ab8047a; script Git blob c485f456846774241482639769df4004337f4f61 verified against executed script. Reproduce by generating prior geometry with scripts/crystal_geometry_audit.py and original coordinate artifact 15683870962, then python scripts/crystal_curvature_minimax.py crystal_geometry_audit.json output.json. Complete output attached in research response. No actual noise or curvature estimate, and quadratic class may be misspecified; probability constraints could tighten bounds. No paid compute used.
