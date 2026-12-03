# Independent CrystalCoder optimizer audit (2026-12-03)
Source archive Git blob 9e786fa4a58754bc004f88b1ffc376d8c598ae66, commit 3da8a2d222bf03299d071a67d3d083294e4ec2ac. Refit all four frozen feature sets on the 36 archived training rows using independent full Newton updates and partial-pivot Gaussian elimination in JavaScript, with the original penalty and offset. No test-based selection. Held-out 23 predictions agree with original within 3.76e-9, gradient norm at most 5.39e-14. Recomputed log loss, Brier and signed bias in results/crystal_independent_refit.json. Two executions of the same function in the JS runtime produced identical JSON; standalone Node wrapper committed (not separately executed in Node).
Paired circular moving-block bootstrap on fixed predictions, 50,000 replicates each, independent xorshift32 stream, block sizes 2,4,8. This is a post-hoc uncertainty sensitivity audit, not a new held-out experiment. Log loss improvements (times 1e6), 95% descriptive intervals:
| contrast | B=2 | B=4 | B=8 |
|---|---|---|---|
| history -> static | [6.47,42.09] | [3.64,44.47] | [.26,46.53] |
| static -> velocity | [-74.04,6.68] | [-67.28,-.02] | [-60.43,-2.19] |
| velocity -> acceleration | [-44.83,-6.05] | [-42.32,-8.23] | [-39.36,-10.13] |
| persistence -> velocity | [-182.85,100.60] | [-153.44,85.99] | [-136.98,85.24] |
| persistence -> acceleration | [-217.37,84.91] | [-185.43,68.97] | [-169.60,72.25] |
Velocity's B=4 upper bound is essentially zero, and changes sign with Monte Carlo stream/block length; avoid treating it as decisive. Acceleration is negative across all three descriptive intervals. No family-level inference; only one trajectory with overlapping forecasts, retrospective bulk logging, no genuine loss or physical compute. Do not tune on inspected scores.
Reproduce: node scripts/crystal_independent_refit.mjs results/crystal_rounded_executed_archive.json /tmp/crystal_independent_refit.json. No new training or inference.
