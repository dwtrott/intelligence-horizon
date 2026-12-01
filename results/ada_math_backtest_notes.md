# Reinforce-Ada generated-answer forecasting, 2026-12-01 UTC

Source revision a9324366cf9e24e53b8274ba9db92010395812ed, inventory [successful CI 46605332265](https://github.com/dwtrott/intelligence-horizon/actions/runs/46605332265), coordinate artifact 15465757430 and raw artifact 15465143457. Four benchmark file SHA256s matched blinded inventory. Actual CSV differs from README: MATH500 lacks all grpo_n32 rows, only 70 unique k=1 coordinates; other three have 100 each. OlympiadBench and competition composite each had 42 exact duplicate rows at k=1, no conflicting duplicate rows. Collapsed exact duplicates only. Competition composite is not pure AIME.

Frozen split committed before examining score magnitudes (61b82e7c8f78f4615348a68839bd730a91e468db); equality-only duplicate audit preceded freeze. Cutoff 525, horizon 100 steps, past support 200 steps (five observations). Primary retains both precursors: 11 training origins/3 runs, 8 test origins/1 run. Reduced Minerva-only sensitivity, also frozen before scores: 12 train/3 runs, 16 test/2 runs. All train destinations <=500 and test origins >=550. No actual general validation CE or verified physical compute coordinate; training step only, not compute. No scale inference. Local actual ZIP-based analysis executed twice, byte-identical result JSON SHA256 aa3975ef2ada36bffbd3ef8f7401386e14bb559d3f22624c1a48dcc7b910317d (NumPy 2.3.5). The committed script additionally checks the full frozen manifest. CI for forecasting itself not yet verified.

| Forecast | Primary log loss | Reduced log loss |
|---|---:|---:|
| Persistence | .64171465 | .64928037 |
| Target trend | .64159823 | .64935693 |
| Level step | .64261099 | .64995251 |
| Level history | .64157405 | .64922922 |
| Level static | .64157694 | .64910026 |
| Level velocity | .64159680 | .64918445 |
| Level curvature | .64161200 | .64918108 |
| Residual step | .64173613 | .64910355 |
| Residual history | .64163769 | .64916639 |
| Residual static | .64162780 | .64914657 |
| Residual velocity | .64161995 | .64922063 |
| Residual curvature | .64160446 | .64934205 |

Reduced level static vs persistence +.000180106 (positive improvement), both held-out runs positive (+.000229951 grpo_n32, +.000130261 normstdtrue), nonoverlapping intervals +.000139563. Three-horizon contiguous block mean sensitivity range [.000087082,.000202397], NOT a confidence interval. Aggregate Brier .00043365 vs persistence .00051631, bias +.00304616 vs -.00101562. Level static vs target history +.000128963, block range [-.000011360,.000174049]. Residual static vs persistence +.000133797, but residual step beats residual static. Reduced residual velocity increment - .000074065; curvature increment - .000121420. Primary residual dynamics improve over residual static but level history (target-only) beats all; one held-out run, no robust derivative support. Calibration collapsed into one 0.3–0.4 bin per scenario; no calibration slope or general calibration claim. Aggregate squared errors on reported pass@1, not item-level Brier scores.

Emergence: all five OlympiadBench runs have 18 eligible below-threshold origins at both 40% and 50%; no two-consecutive confirmed crossings in the complete 50..1000 step histories. 90 risk origins, zero positives per threshold. No classifier fit; minimum distinct trajectories per class not met. Do not change thresholds to create events.

Reproduce using downloaded raw and coordinate ZIP artifacts: python scripts/ada_math_backtest.py ada-raw.zip ada-coordinates.zip results/reinforce_ada_frozen_manifest.json ada_math_results.json. The training trajectories are related RL experiments and not independent model families. No paid compute. Next: verify publisher's matched compute accounting and step provenance; seek independent model families with dense actual generated-answer histories and nontrivial sustained threshold crossings. Do not treat this as a demonstration of emergent intelligence.
