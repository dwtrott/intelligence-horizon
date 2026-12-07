# 2026-12-07 — Uniform criticality under coefficient perturbations

Parent: 6ce685185adfb3944915ddf390c3bf0a4bf24fe8. This extends the fixed-coefficient certificate to entire deterministic boxes, not confidence sets for fitted models.

## Derivation

For the arrowhead equilibrium Jacobian with rows (A,B,C), (E,a,0), (F,0,b), set Q0=Aab, K=BEb+CFa, s=A+a+b. The determinant q=Q0-K, and t=Aa+Ab+ab-BE-CF. The previous Schur crossing quantity D=1-t+sq-q² admits an exactly equivalent factored expression

D=(1-ab)(1-Aa)(1-Ab)+BE+CF+(2Q0-s)K-K².

Proof: the first product expands to 1-(Aa+Ab+ab)+sQ0-Q0², and substitution of t and q supplies the other terms. This reduces dependency cancellation in interval evaluation. All coefficient values and interval endpoints are treated as rational enclosures. The parent derivative and complex interval normal-form implementation is otherwise retained. The x bracket width is 30 times the coefficient radius (computed as a decimal and then used exactly); pilot evaluation motivated that choice. No claims of optimality.

For each fixed coefficient vector in a box, the invariant state domain is [-1,1]×[0,1]² because tanh maps into (-1,1) and a,b remain between zero and one. Uniform opposite signs at bracket endpoints and strictly negative D_x over the bracket give a unique root within that bracket for every vector. The remaining stable multiplier and nonreal unit pair follow from the parent factorization. Strict mu_x>0 and D_x<0 imply an outward crossing. If also d<0 and the resonance gaps hold, the standard local supercritical Neimark–Sacker theorem applies separately to every vector. This does not establish a uniform attracting-curve radius or exclude other crossings elsewhere.

The implicit function theorem gives x_theta=-D_theta/D_x and mu_critical,theta=mu_theta-mu_x D_theta/D_x. In particular D is independent of alpha along the equilibrium branch, and mu(x)=atanh(x)/x-alpha-(c+w+v)x²-e x⁴. Hence changing alpha alone shifts the critical mu by precisely minus the change in alpha and leaves the critical x and its Jacobian unchanged. Even perfect state-space geometry does not identify the absolute control-parameter threshold without knowing this offset. This yields a simple falsifiable calibration test under controlled driver variation; not an LLM result.

## Executed results

Both teacher and frozen learned model certify all eight checks for radii through 3e-8, the largest successful radius in the tested grid. Both certify outward nonresonant spectral crossing through 1e-5. At 1e-7 the normal-form enclosure first includes zero; at 1e-4 even the nonresonance check is inconclusive and the complex square-root enclosure is invalid. These are failures of this certificate, NOT evidence of a changed bifurcation type. Natural interval dependency can be severe.

| Radius | Teacher spectral/full | Learned spectral/full |
|---|---|---|
| 1e-10 | yes/yes | yes/yes |
| 1e-9 | yes/yes | yes/yes |
| 1e-8 | yes/yes | yes/yes |
| 3e-8 | yes/yes | yes/yes |
| 1e-7 | yes/open | yes/open |
| 1e-6 | yes/open | yes/open |
| 1e-5 | yes/open | yes/open |
| 1e-4 | open/open | open/open |

At 3e-8, outward-rounded radial coefficient enclosures are teacher [-0.582813,-0.143555], learned [-0.585365,-0.142085]. Critical mu enclosures respectively [0.011284612921,0.011284925031] and [0.011570657376,0.011570968314]; disjoint, so even under these boxes the learned model has a later crossing. At 1e-5, spectral crossing mu is enclosed by [0.011232792824,0.011336829451] and [0.011519032041,0.011622677792], also disjoint. These are not error bars from samples. Box radii are far smaller than some teacher/learned coefficient discrepancies; no statistical generalization to uncertainty in fitted coefficients is justified.

## Empirical and architectural implications

For bounded capability vector fields, an own-state null dx_i/dt=x_i(1-x_i) f_i(x_i,u) has zero cross derivatives at fixed measured driver u; coupled alternatives replace f_i by f_i(x,u). Selective matched interventions need to vary x_j while holding x_i and true driver history fixed. A trajectory fit alone does not establish transverse derivatives, and a varying driver can create apparent oscillations even under the null. Stability analyses require a frozen autonomous map/equilibrium (or explicit return map), not arbitrary training checkpoints. The current calculation establishes robustness to small deterministic coefficient perturbations in a constructed nonlinear model only. The scalar equilibrium closure is certified stable at the full crossing within the smaller boxes; a scalar Markov map cannot represent the conjugate pair. This constrains dynamical dimension, not parameter count or measured compute. A reduction comparison should include calibration shifts as well as matched held-out responses and inference budgets.

Checked the actual linked OLMo2 training report at https://api.wandb.ai/links/ai2-llm/izdtrtu0 : accessible representation had no metric rows. The README link labeled training data leads to https://github.com/allenai/OLMo/blob/main/configs/official-1124/provenance.csv (dataset directory provenance, not checkpoint evaluation metrics). Amber's linked report https://wandb.ai/llm360/Amber?nw=lnzi8o2g4z was inaccessible through the web retrieval tool. OLMo2 1B and 7B each document three stage-2 data-order runs starting from shared stage-1 weights (https://github.com/allenai/OLMo); these are conditionally distinct branches, not independently pretrained models. No new numeric panel acquired, no new real-data forecast scored, no evidence of architectural superiority or LLM causal coupling. Do not further optimize the reused Pythia holdout. Future empirical gate: immutable run histories with exact metrics, training stage, run/seed provenance, comparable evaluation protocols, whole-branch holdout, train-only feature fitting/calibration, paired trajectory uncertainty, persistence and historical averages alongside flexible common-driver models.

## Reproduce and limitations

Run node run.cjs here to regenerate results.json and summary.svg. Exported functions were independently executed from refetched immutable source and both outputs matched byte-for-byte (audit.json). Initial uncommitted source transformation had a syntax error and was corrected before commit. The interval code is not externally audited or machine-checked; normal form intervals are dependency-sensitive and intentionally conservative. Standalone Node wrapper and SVG visual rendering not separately tested. No paid compute. No new architecture training or measured inference savings. The box test is exploratory and does not quantify fitted-parameter statistical uncertainty.
