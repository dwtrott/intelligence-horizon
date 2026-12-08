# 2026-12-07 — Validated secondary Neimark–Sacker crossing

Parent: 7bb5f4bd2958fbc669223b1de3998401fa0665dc, draft PR #8. Closes the interval-arithmetic gap in secondary-normal-form. No new fits or paid compute.

## Exact spectral crossing test

For the bounded unforced map from the parent, parameterize positive equilibria by x, z_i=x² and mu=atanh(x)/x-alpha-(c+w1+w2)x²-e x⁴. The characteristic polynomial of the full equilibrium Jacobian is P(r)=r³-s r²+t r-q with s=trace, t=sum of principal second minors, q=determinant. Set D=1-t+s q-q². When D=0, the polynomial factors exactly as (r-q)(r²-(s-q)r+1). Therefore 0<q<1 and |s-q|<2 prove that the third root is stable and the other roots are a simple nonreal conjugate unit pair. Their real part is (s-q)/2. Restricting it strictly between 0 and 1 excludes all resonances of orders 1 through 4. Continuity and simplicity imply a differentiable local branch of each root. Away from the crossing, write roots r,lambda,conj(lambda), p=|lambda|² and v=2 Re(lambda); then s=r+v, t=p+rv, q=rp and
D=(1-p)(1-rv+r²p)=(1-p)|1-r lambda|².
Thus at the crossing dD/dx=-(dp/dx)|1-r lambda|². A strictly negative derivative of D and strictly positive derivative of mu certify an outward transversal crossing as mu increases. This is an exact algebraic argument, not an eigenvalue tolerance heuristic.

## Interval construction and normal form

The implementation uses integer endpoints scaled by 10^24 with BigInt arithmetic, flooring lower endpoints and ceiling upper endpoints of multiplication/division and integer square root. All input decimals are treated as exact rationals (teacher cubic exactly 1/3, frozen learned decimal coefficients as archived). For positive x<1, atanh(x)/x = sum_{k>=0} x^(2k)/(2k+1). Truncate before k=N=18; remainder is between zero and x^(2N)/(1-x²), derivative remainder between zero and x^(2N-1)/(1-x²) since 2k/(2k+1)<1. Automatic interval differentiation gives D' and mu'. Endpoint opposite signs give existence by IVT; strictly negative derivative on the whole bracket gives uniqueness there. No global uniqueness assertion.

At the unknown exact root, enclose lambda=Re(lambda)+i sqrt(1-Re(lambda)^2) directly from the factorization. For arrowhead Jacobian A, choose right eigenvector qvec=(1,A21/(lambda-a),A31/(lambda-b)) and normalize the bilinear left eigenvector l so l qvec=1. The complex interval solves for h11 and h20 use arrowhead elimination; all divisions reject a denominator enclosure containing zero. Compute the standard radial coefficient d=Re(conj(lambda) l[C(qvec,qvec,conj(qvec))+2 B(qvec,h11)+B(conj(qvec),h20)])/2, then divide by ||qvec||² for the unit right eigenvector convention. Here B and C are second and third derivatives, as in the parent. Reference: Kuznetsov and Sacker, https://www.scholarpedia.org/article/Neimark-Sacker_bifurcation . This validates the sign using outward-rounded interval arithmetic, rather than assuming the earlier floating-point result is accurate.

| Enclosure (rounded outward for this table) | Teacher | Frozen learned |
|---|---|---|
| x | [0.16678479372,0.16678479373] | [0.16668078531,0.16668078532] |
| mu | [0.01128476897500,0.01128476897638] | [0.01157081284368,0.01157081284506] |
| D' | [-0.033315916,-0.033315915] | [-0.033332469,-0.033332468] |
| d | [-0.363050160,-0.363047943] | [-0.363588527,-0.363586290] |
| real third multiplier | [0.700101837419,0.700101837426] | [0.700145110237,0.700145110244] |
| scalar closure multiplier | [0.977745016724,0.977745016730] | [0.977863068103,0.977863068109] |

All eight checks passed in each model. Complete exact interval endpoint strings, including signs at endpoints and derivative enclosures, are in results.json. Conditional only on correctness of the interval implementation and the standard smooth bifurcation theorem, both fixed-coefficient constructed maps have a local supercritical Neimark–Sacker bifurcation, with an attracting invariant closed curve on the increasing-mu side sufficiently close to criticality. No claim of quasiperiodicity for every parameter, globally attracting cycles, or validated radius of the local regime. This does not certify uncertainty over estimated model coefficients, nor does it establish a bifurcation in real intelligence.

## Implications and falsifiable empirical criterion

The instantaneous scalar closure has all equilibrium branches but its multiplier is strictly inside the unit disk at each respective full-system crossing; it cannot preserve a complex critical pair at all. Any smooth local reduction preserving that real two-dimensional invariant eigenspace must retain at least two real dimensions (or explicitly represent memory). This is a dynamical dimension constraint, not a neural parameter/FLOP lower bound. A practical test is to compare a reduction preserving both delayed signed response and complex critical modes with equally budgeted conventional pruning and with a scalar closure; evaluate on unseen control trajectories around a frozen equilibrium, not arbitrary moving checkpoints. A coordinate-separable bounded common-driver null dx_i/dt=x_i(1-x_i) f_i(x_i,u) predicts identical own-state responses under selective other-coordinate perturbations and identical drivers. Oscillations alone do not reject that null with time-varying or unmeasured drivers. The numerical certificate is valid only for the stated map, not regressions along a training schedule.

## Empirical track and limitations

Do not treat repeated reuse of Pythia's 19 large-change events as new evidence. Confirmed public documentation again for OLMo2 stage-2 data-order seeds (https://github.com/allenai/OLMo) and Amber evaluation logs (https://huggingface.co/IFM/Amber). DataDecide (https://huggingface.co/datasets/allenai/DataDecide-eval-instances) is already represented in this PR, so it is not automatically an independent replication. OLMo and Amber documentation does not itself supply an immutable complete per-checkpoint metric panel. No new independent numeric panel was obtained or scored in this milestone; the previously negative common-driver comparisons stand. Acquisition of actual comparable per-checkpoint logs and counts with provenance, multiple independent training runs and predeclared holdout/calibration remain the empirical gate. No new model architecture, matched-budget hardware test or inference savings measured.

The root brackets are exploratory, selected from previous point estimates; the certificate is deterministic, not statistical inference. Bounds are for fixed coefficient values, not confidence sets. Code is not Lean-certified or externally audited. The numerical and plotting functions were independently refetched and re-executed; JSON and SVG byte equality passed. Standalone Node wrapper and visual SVG rendering were not separately tested. No paid compute.

## Reproduce

Run node run.cjs in this directory. All arithmetic for certificate checks is integer/interval; floating-point is used for plot coordinates only. Protocol commit 5b5a783d3d3e750049ccc3cb4c096e03877b5fd9; reproduction audit.json records the immutable verification input commit.
