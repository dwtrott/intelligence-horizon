# Derivative noise geometry (2026-12-02)

Outcome-free diagnostic on previously acquired Smol coordinate inventory. Input smol_coordinates.json SHA-256 b472f9dae8afbc443f5f0b580bda9ffcb729588d9cb832aea77b5ed42176ded4; upstream revision 9242b1e837f3e89178776dac0ef2d7634486ab3e. Reproduce using python scripts/smol_derivative_geometry.py smol_coordinates.json smol_derivative_geometry.json (NumPy). Two local runs yielded byte-identical output SHA-256 d67ac788c135f92fff0f6250ef910f0ac82e485eec8e8ec0b1a3b3d38f05563e. Committed script Git blob 5d0be12c216745461a560f325677da3c93795d14 independently matched local script.

Let x=(tokens-origin)/H with H=4,718,592,000 tokens. For the latest five checkpoint coordinates, X has columns 1,x,x^2, and a and b are rows 1 and twice row 2 (zero indexed) of X's pseudoinverse. Horizon-scaled velocity and acceleration estimates are a*y and b*y. Under independent homoscedastic checkpoint score errors with variance s^2, the conditional noise covariance matrix is s^2 times [[a*a', a*b'], [b*a', b*b']]. Under arbitrary covariance Sigma, replace this by W Sigma W' with W the two-row derivative operator. For the regular five-point grid x=(-4,-3,-2,-1,0)/3 the exact weights are:
- a=(39/35,-81/70,-12/7,-39/70,81/35)
- b=(18/7,-9/7,-18/7,-9/7,18/7)
- noise variance factors 783/70 and 162/7; covariance factor 108/7.
- correlation 4*sqrt(435)/87 = 0.9589266; squared correlation 80/87.
- b-(40/29)*a has noise covariance zero with a under the assumed model; its noise variance is 54/29 times s^2. This is a reparameterized derivative combination, not a pure acceleration estimator or an improvement in information content. An invertible reparameterization alone cannot improve an unregularized fit; use noise-aware regularization or an explicit measurement error model if tested later.

The script verifies exact polynomial moments for all windows. Numeric results:

| Candidate coordinates | Windows | Regular windows | Velocity noise SD factor min/max | Acceleration SD factor min/max | Correlation min/max |
|---|---:|---:|---|---|---|
| Attention |644|624|3.344505 / 33.445051|4.810702 / 481.070235|0.952384 / 0.976836|
| Learning rate |360|320|1.708422 / 33.445051|1.107823 / 481.070235|0.952384 / 0.982322|

Regular-grid factors 3.344505 and 4.810702; the densest windows have ten times the velocity SD and 100 times the acceleration SD at the fixed forecast horizon. The result concerns measurement noise propagation, not actual observed noise magnitude, derivative bias, or empirical forecast quality. Coordinates are metadata distinct times, and duplicate locations are not preserved in this archive; these are candidate windows and not necessarily the windows used in previous outcome fits. No scores read, no simulated outcomes, no post-hoc changes to previous results.

Next validation should freeze a horizon-normalized minimum observation span and maximum noise gain (selected from training-side metadata only), report excluded coverage, and estimate/check noise covariance rather than assuming independent checkpoint scores. Same benchmark items across checkpoints may be strongly dependent. Use schedule-aware baselines and unchanged common test rows. No new held-out performance claims.
