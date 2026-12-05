# First observed AIME threshold passage — executed 2026-12-03
Protocol 0dbe533fda8a89fe46d4044483f74e1aef816021; code a6efd1fac8f499977ba3f98138a186b40dfab619, committed Git blob 58af9a6dfefe182b3518f93710df19833593a772 equals executed local git hash-object. Python 3.13.5 NumPy 2.3.5. Two executions byte-identical, JSON SHA256 84d7fd224e4c5b3a7ccbd1044adcb38c52da0c54a2473726a3d07dd10239aed7, script SHA256 4096f0dfaf47d6250c3ffc8d97006881dd0b8a01aad482418a2005101930949d. Full JSON accompanies report; reproduce from exact archived inputs. Reconstructed all 717 panel observations and verified canonical input hashes; every frozen train/test target history and destination verified against the full zero-start panel. Independent scalar arithmetic agrees exactly for all 408 model/event probabilities and log losses within 1e-14. No CI run claimed.
 
## Results
56 training risk origins, 0 positive events (both definitions); 34 held-out risk origins vs previous 46 current-below origins, 12 excluded after previous crossing. Four of five 7B runs eligible: fifth crossed at step 80, before frozen test origin >=240. All four eligible runs cross eventually; first observed crossing steps 520, 400, 440, 280, respectively. 8 positive entry windows correspond to 4 distinct first crossings; only 1 repeat-positive origin (1 run). Equal-run observed rates .3982142857 and .025; raw rates 8/34 and 1/34. Across full panel 2/8 small runs cross at some point (580, 700), 5/5 large runs; unequal run durations and ancestry prohibit causal scale inference.

| Model | Entry log loss | Entry Brier | Entry bias | Repeat log loss | Repeat Brier | Repeat bias |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | .54735506 | .16501506 | -.16596178 | .14108922 | .03363947 | +.06834273 |
| Average | 1.41118710 | .35707470 | -.36331454 | .12828247 | .02470430 | -.01497494 |
| History | 1.40838375 | .37118454 | -.37734962 | .12699533 | .02463835 | -.01622807 |
| Static | .97748427 | .32701985 | -.31926692 | .10309287 | .02377160 | +.00054825 |
| Velocity | .95399670 | .32189905 | -.31080827 | .10510794 | .02393978 | +.00247494 |
| Acceleration | 1.20990268 | .35329497 | -.35499687 | .12699533 | .02463835 | -.01622807 |

Bias = prediction minus observed. Paired old minus new log loss, exhaustive 4^4=256 equal-run bootstrap resamples, descriptive 95%:
- Entry static->velocity +.02348757 [.00775950,.03811540], 3/4 runs; velocity->acceleration -.25590598 [-.31571063,-.17916023], 0/4; persistence->velocity -.40664164 [-1.18160655,.11293920], 2/4.
- Repeat static->velocity -.00201507 [-.00343151,-.00056820], 0/4; velocity->acceleration -.02188738 [-.10708952,.02903864], 3/4; persistence->velocity +.03598128 [-.08261956,.17076412], 3/4.
- Earliest eligible origin per run: entry persistence .32146704, static and velocity both .64625437. Last eligible origin (hindsight diagnostic only) persistence 2.13438386, static 2.50205815, velocity 2.31525455. Last eligible is outcome-selected in this observed dataset and not a prospective selection rule; correct the protocol's ambiguous wording on this point.
 
Velocity's earlier advantage for repeated proficiency does not survive the strict first-passage risk set. A single positive repeat event cannot establish calibration or generalization, and the risk set has no non-crossing 7B run. Entry velocity improves static but substantially trails persistence and underpredicts entry by 31 pp. No stronger evidence for genuine emergence.
 
## Reproduce
From repo root, with prior path forecast archive (see results/one_shot_path_forecast_findings.md):
```sh
PYTHONPATH=scripts python scripts/one_shot_panel_archive.py
python scripts/one_shot_first_passage.py one_shot_panel.json one_shot_path_forecast.json first_passage.json
```
Canonical path hash b41769ddd0175dba2708ead2f04dae1e5542614e5fd86bdc78ca9d41a2f575ab; the protocol contains an extraneous noncanonical checksum explicitly marked NOT the path checksum. No changed split, fitted model, residuals or threshold. This is retrospective on inspected Qwen-family data; logged step only, no validation loss or physical compute. First observed crossing is not first acquisition of latent reasoning. Four related clusters and overlapping forecasts, not population inference. Last-eligible diagnostic is hindsight. No paid compute.
