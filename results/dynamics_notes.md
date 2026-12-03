# Derivative milestone (2026-11-30)

Executed the actual committed JavaScript implementation on the 75 archived real Pythia source rows at upstream revision a19eecb807ec2c79a39ebf18108816e6ffffc1d5; 35 held-out forecasts, five sizes. All six old baseline log losses match archived_pilot.json within 1e-9. See archived_dynamics.json for predictions, calibration bins, Brier scores, and paired descriptive bootstrap intervals.

Protocol: unchanged 70k cutoff, 10k-step horizon, unseen nominal size. Trailing five complete observations only; actual step spacing; linear slope (minimum three observations), quadratic curvature (minimum four). Missing derivatives are zero with availability flags shared by comparison models. Fixed ridge .01. Target-history slopes and curvature as an additional control. No test-based tuning. This is an exploratory extension of already inspected splits, not a fresh confirmatory holdout.

| Model | Log loss |
| --- | ---: |
| E: loss + compute + target history + prerequisite levels | .594659059 |
| M: E + availability flags | .594644615 |
| S: M + precursor slopes | .594720659 |
| Q: S + precursor curvature | .594774580 |
| T: M + target slopes and curvature | .594675253 |
| U: T + precursor slopes and curvature | .594757130 |
| Persistence | .594365234 |

Paired M minus Q = -.000129965 (size bootstrap 95% interval [-.000567800,.000195452]); T minus U = -.000081876 ([-.000227670,.000042190]); persistence minus Q = -.000409346 ([-.000942106,-.000022692]). Positive would favor derivatives. Q loses to persistence in all five sizes. M minus Q slope versus log10 size = -.000266563 per decade, exploratory, not evidence of universal scale dependence. Only 20 training-eligible rows pooled across sizes have slopes, 15 have curvature; folds have fewer. Shared model family and overlapping fits mean intervals are descriptive.

Full-panel workflow configured to reproduce this pilot, convert the pinned upstream panel and check all old baselines on identical coverage before interpreting new scores. New CI execution not yet verified. If complete-case coverage differs, diagnose before comparing prior reported full scores.

Independent-family lead: https://github.com/allenai/OLMo documents OLMo2 stage-1 1B, 7B and 13B training checkpoint series and links to public W&B runs; verify actual benchmark histories and metric/prompt equivalence before modeling. The linked provenance CSV is a training-corpus inventory, not an eval panel. Distinguish pretraining and stage changes; compare token-based horizon and matched loss units. Freeze an independent-family test and a genuinely low-baseline capability onset definition before reading outcomes. No paid compute used.
