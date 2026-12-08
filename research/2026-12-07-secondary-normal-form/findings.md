# 2026-12-07 — Secondary normal form and failure of instantaneous closure

Follow-up to off-grid-feedback (0e6730d; PR #8). This is exploratory numerical continuation, not a fresh LLM experiment. The previous learned coefficients are frozen and read from the prior archive. No new fitting or paid compute.

## Normal-form calculation

Use the unforced map F(x,z)=(tanh((alpha+mu)x+c x^3+e x^5+x w z), Dz+(I-D)1 x²). The compact box is invariant. At the positive nonzero equilibrium z_i=x², mu=atanh(x)/x-alpha-(c+sum(w))x²-e x⁴. Parameterize the branch by x and locate the complex unit-modulus crossing by bisection. The hidden block D is diagonal and the full derivative is the arrowhead matrix documented in the parent milestone.

Write A=DF, B=D²F, C=D³F at the equilibrium, with derivatives not divided by factorials. For the inner polynomial g of tanh, t=1-x², t2=-2xt, t3=-2t(1-3x²). Then B_0(u,v)=t2 Dg(u)Dg(v)+t D²g(u,v); C_0(u,v,h)=t3 Dg(u)Dg(v)Dg(h)+t2 times the sum of the three pairwise second derivatives multiplied by the remaining first derivative+t D³g(u,v,h). Hidden B_i=2(1-a_i)u_0 v_0 and C_i=0. All derivatives in code are analytical.

Use the standard Neimark–Sacker coefficient (Kuznetsov and Sacker, https://www.scholarpedia.org/article/Neimark-Sacker_bifurcation): let A q = lambda q, l A = lambda l, l q=1 (l is the conjugate transpose of the adjoint eigenvector), norm(q)=1. Set h11=(I-A)^(-1) B(q,qbar), h20=(lambda² I-A)^(-1) B(q,q). Then d=Re[conj(lambda) l (C(q,q,qbar)+2 B(q,h11)+B(qbar,h20))/2]. The code solves complex linear systems with pivoting and records residuals.

| Quantity | Teacher | Frozen learned model |
|---|---:|---:|
| mu at crossing | 0.011284768975193614 | 0.011570812844209183 |
| Remaining eigenvalue | 0.7001018374232457 | 0.7001451102405463 |
| d | -0.363049051196907 | -0.3635874086415413 |
| Modulus slope (central h=1e-6 in x) | 1.3418898884256012 | 1.3493482463429372 |
| Minimum low-order resonance gap | 0.026872339020236825 | 0.02680290598926341 |
| Scalar instantaneous closure multiplier | 0.9777450167279527 | 0.9778630681062673 |

The positive crossing slopes, negative cubic radial coefficients, nonzero low-order resonance gaps and stable third multipliers are numerical evidence for a local supercritical Neimark–Sacker bifurcation on both branches. Conditional on the exact inequalities and smooth simple crossing, the theorem gives a locally attracting invariant closed curve on the increasing-mu side; not necessarily quasiperiodicity at every parameter. No interval arithmetic, validated transversality, or invariant-curve simulation: do not call this a rigorous numerical certificate. Coefficient magnitude depends on normalization. Relative difference in d is about 0.15%; no statistical uncertainty from a single fitted model.

## Exact equilibrium preservation is not dynamic preservation

Replace both hidden states by instantaneous equilibrium values x². The scalar map is tanh((alpha+mu)x+(c+sum(w))x³+e x⁵). It has precisely the same equilibria as the full model and the same origin pitchfork coefficient. Along the nonzero branch its derivative is (1-x²)[atanh(x)/x+2(c+sum(w))x²+4e x⁴]. At the full secondary crossing the scalar multiplier is about .978, hence locally stable by numerical evaluation. An autonomous smooth scalar discrete map cannot have a complex conjugate multiplier pair; hence no Neimark–Sacker transition of a fixed point is possible in that reduced representation at any parameter. This is an exact obstruction, independent of floating-point results. The scalar closure preserves equilibrium behavior but structurally cannot preserve the secondary oscillatory instability. A smooth exact reduction that intertwines Jacobians and preserves the critical eigenspace needs at least two real state dimensions for a nonreal pair; this is an observable dynamical dimension lower bound, not a neural parameter or hardware bound.

For the bounded common-driver null dx_i/dt=x_i(1-x_i) f_i(x_i,u), fixed matched driver and own initial state imply identical trajectories by uniqueness; the null excludes endogenous cross-state responses, not correlations through hidden inputs. A selective intervention changing hidden memory while holding own state and driver fixed can reveal opposing signed delayed responses (parent result); in a real network selectivity must be independently audited. A stable scalar score or equilibrium manifold is not evidence against oscillatory hidden modes. Conversely, observed oscillations alone do not identify endogenous coupling if the driver is not measured/clamped. Use equilibria under frozen drivers or periodic orbit return maps, not arbitrary regression eigenvalues.

## Independent empirical track: acquisition leads, not results

Do not re-tune the Pythia panel (168 forecasts, 19 events). Allen AI's OLMo repository https://github.com/allenai/OLMo documents public W&B runs for OLMo2 1B, 7B and 13B, and three 1B stage-2 data-order seeds 42069, 666, 42. Amber https://huggingface.co/IFM/Amber documents 360 checkpoints and public evaluation logs. These are candidate sources, not yet verified downloadable panels or confirmed unused by earlier repository milestones. Stage-2 seeds share a predecessor and are not independent from initialization. Before scoring, audit overlap, align task definitions, training-step/token horizons, stage and data mixture; obtain immutable exported per-checkpoint metrics and counts. Hold out whole runs/families, use only earlier destinations for fitting and separate calibration, report persistence/historical averaging and flexible common-driver baselines including measured stage/schedule/loss and aggregate proxies. Report paired run-level losses with uncertainty, and use threshold events predeclared independently of test outcomes. Three seeds alone are insufficient for population inference; selective interventions require additional controls. No new real-data fit this milestone; previous negative results stand. No measured inference speedup or sleep-induced architecture improvement.

## Reproduction

Source, numeric JSON and SVG are included. Refetched source reproduced both exactly: true. Maximum eigen residual 3.0242196130828062e-15, maximum linear solve residual 3.9012384425359255e-16. Standalone Node and visual SVG rendering not tested. No paid compute.
