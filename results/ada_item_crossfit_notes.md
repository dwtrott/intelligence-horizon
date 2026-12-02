# Item-group cross-fit results (December 2026)

Protocol: 37806cbab03e2a4376a2ef3558a1961270b29094. Implementation: 565175b26e96eed8f98662e006e18f20b1674bbd. Local Git blob b803db9ef489a9340f3286ca49790a85a8e74a21 matches GitHub contents API. All five input archive SHA-256 hashes verified by loader. Two local executions produced byte-identical output, SHA-256 344deba2fbdc5cebc842335405acb8beacd9199c3fd5e3885fe6812ced48a63e (287469 bytes). Reproduce from the five ZIP archives named in scripts/ada_item_transfer.py:
`OPENBLAS_NUM_THREADS=1 python scripts/ada_item_crossfit.py ARCHIVE_DIR ada_item_crossfit.json`.

Hash-group sizes: 149,126,117,150,133. All 10800 test item-origins predicted exactly once per variant; weak 4586. Each fold excludes held group's item-level labels from regression, but aggregate target history still contains those items' early outcomes; reference features of held items are explicitly allowed at inference. Not a new-item generalization claim.

Primary equal-two-reference variant (log loss lower better; calibration ECE in probability units):

| Model | All item LL | Weak item LL | All ECE | Weak ECE |
|---|---:|---:|---:|---:|
| Persistence | .274117276 | .074086733 | .004942041 | .005289091 |
| Base | .274165531 | .074150973 | .006631824 | .005593460 |
| Own dynamics | .273095558 | .073915973 | .006512961 | .005507784 |
| Static Minerva | .273112663 | .073911491 | .006497892 | .005501190 |
| Minerva velocity | .273098294 | .073906846 | .006470194 | .005486835 |
| Minerva curvature | .273086558 | .073897641 | .006378842 | .005454125 |
| Static reference | .273061132 | .073722184 | .006485426 | .004827041 |
| Reference velocity | .273066740 | .073693613 | .006497412 | .004721112 |
| Reference curvature | .273056047 | .073668318 | .006367441 | .004619973 |

Weak MSE persistence .000567213, full reference .000535680; bias +.005289091 vs +.004619973. All-item MSE .005467861 vs .005119438; bias +.001292156 vs +.005767410. Aggregate LL .650160796 vs .650160331 (negligible), base .650150162 better.

Weak incremental LL reductions (units 1e-6):
| Group | Static to velocity | Velocity to curvature | Persistence to full |
|---|---:|---:|---:|
| All | 28.571 | 25.295 | 418.415 |
| GRPO n32 | 32.280 | 24.294 | 450.470 |
| Ada n8 normstdtrue | 25.139 | 26.221 | 388.757 |
| Strict disjoint origins 550,900 | 26.840 | 23.631 | 360.872 |

Weak leave-one-hash-group sensitivity: velocity [26.328,30.675], curvature [23.207,27.770], persistence to full [406.755,439.987] in 1e-6 LL. Leave-two-adjacent-origin sensitivity respectively [25.246,31.453], [23.065,27.229], [388.249,453.386]. Descriptive only; no independent population confidence intervals. Three-reference sensitivity full weak LL .073669988. Two references suffice on this panel. Full model loses to Minerva curvature on all-item GRPO n32 and strictly disjoint all-item forecasts. Weak static reference explains ~76.5% of reference increment relative to Minerva curvature. Reference derivatives do not consistently improve all-item forecasts or overall calibration.

Prior inspection of test labels, shared item identity, aggregate feature contamination of item-level exclusion, grading discrepancy, related RL runs and missing general validation loss/physical compute prevent confirmatory interpretation. No new emergence events, no scale inference, no paid compute. A new independent-family target metadata gate is implemented separately; do not treat final model-card scores or training reward as checkpoint benchmark histories.
