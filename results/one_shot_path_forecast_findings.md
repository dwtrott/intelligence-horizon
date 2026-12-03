# Continuous-path event forecast: December 2, 2026

Protocol 0280f4699135e25cb33048a991855ee2151ca9c9; implementation d61132b5e391ccae636dd704205764b6911f12ac; dependence audit f853aa022515c3e9f00352367e60c5308b746c94. Retrospective: previously examined outcomes, frozen coordinates, not fresh confirmation. 56 source origins/8 runs/zero positive events; 61 test origins/5 7B runs/6 positive origins from 3 distinct events. The equal-run event rate is .18571429 (raw origin rate 6/61). Leave-run-out residual paths use training destinations <=240 only. For two future steps, estimate joint event probability by applying the existing threshold rule to each paired residual draw. Smoothing is fixed at .5/(56+1) for a zero empirical probability. This also assigns a small probability to structurally impossible events; see separate diagnostic below.

| Model | Event log loss | Event Brier | Signed bias | Future level log loss (origin weighted) |
|---|---:|---:|---:|---:|
| Training frequency | .88675408 | .18253309 | -.17694236 | NA |
| Persistence | .25995841 | .09329655 | .04221387 | .52844154 |
| Average | .24872782 | .08361503 | -.05620718 | .52656467 |
| History | .47988397 | .14498923 | -.13882206 | .52798398 |
| Static | .35727708 | .12598147 | -.12001671 | .52799982 |
| Velocity | .35801719 | .12605124 | -.11524645 | .52725576 |
| Acceleration | .56035643 | .16114687 | -.16200501 | .53504850 |

Paired improvement (old loss minus new): history -> static .12260689 [-.01106348,.33989482]; static -> velocity -.00074011 [-.00695424,.00547401]; velocity -> acceleration -.20233923 [-.39583576,-.00884270]; persistence -> average .01123059 [-.20288719,.21889383]. Exhaustive 5^5 run bootstrap, descriptive not population inference. Breaking residual dependence worsens aggregate log loss for all six path models (e.g. static .45624524, velocity .44212461, average .25890321), but all paired-vs-independent intervals cross zero. This is evidence of sensitivity to assumed temporal dependence, not a validated joint law.

## Additional post hoc structural diagnostic
46 of 61 origins cannot confirm the event in the next two observations because current accuracy is below .25. Of the 15 eligible origins, five already have two above-threshold observations; ten need both future observations to exceed the threshold. Six of 15 are positive. Conditional origin-weighted log loss: average .71835037, persistence .86725464, history .93340882, static .76062967, velocity .75882280, acceleration 1.40695214. This is a different weighting from primary metrics and is descriptive. With marginal exceedance probabilities u,v and no dependence assumption, the two-future-step conjunction is bounded by max(0,u+v-1) and min(u,v). The one-future-step case is identified by u; structurally impossible cases are exactly zero. Both paired and independent raw estimates satisfy all bounds. Average interval widths over the 15 eligible origins: persistence .139286, average .185714, static .110714, velocity .146429, acceleration .023810. Max width .482143 for average. Narrow acceleration bounds reflect low modeled probabilities, not confidence in the model. These are conditional identification ranges, not confidence intervals; marginal estimates themselves are uncertain.

## Reproduction and verification
Source panel is permanently encoded in scripts/one_shot_panel_archive.py at d7c9cca7f6abbc694dc36865715c08db8927339f. Use existing authenticated one-shot-math-transfer.zip or reconstruct via PYTHONPATH=scripts python scripts/one_shot_panel_archive.py then zip one-shot-math-transfer.zip one_shot_panel.json (panel digest asserted, ZIP metadata immaterial). Run:
```sh
python scripts/one_shot_path_forecast.py one-shot-math-transfer.zip one_shot_path_forecast.json
python scripts/one_shot_dependence_audit.py one_shot_path_forecast.json one_shot_dependence_audit.json
```
Local NumPy 2.3.5, both scripts executed twice byte-identically. Exact Git blob IDs matched executed files (aec15ca311125aeca82951af4dc418255cbff964 and 21c528df636a39fb1c3310672f247724e6f50448). Main result SHA256 b41769ddd0175dba2708ead2f04dae1e5542614e5fd86bdc78ca9d41a2f575ab; diagnostic c8665653df668bc8f9a00563d51609e7cd3109fbb427b7b304de3febebdaa564. Independent scalar metric aggregation verified primary event log losses to 1e-13, and augmented least squares checked ridge fits to 1e-10. Prefix feature equality and event rule checked. No new CI execution verified. Full JSONs retained as accompanying conversation artifacts, permanent repo contains exact sources, input encoding and numerical summary/checksums.

## Acquisition and limitations
New external candidate PW-OPSD (https://github.com/SaFo-Lab/PW-OPSD) explicitly covers Qwen3, R1-Distill-Llama and OLMo3 on four math benchmarks, but documented evaluation selects step 100; checkpoints every 25 do not imply scored longitudinal panels. No public multi-checkpoint scores located in the README; reject as a ready-to-fit time series. SmolLM3 official card (https://huggingface.co/HuggingFaceTB/SmolLM3-3B) gives distinct reasoning/non-reasoning endpoints, not a matched longitudinal panel. Contamination warning (https://arxiv.org/abs/2507.10532) motivates independent clean generated tasks; not evidence that this specific panel is contaminated. Next gate: acquire actual repeated held-out benchmark measurements on independent architecture with loss/compute and explicit evaluated checkpoint + availability, ideally positive and negative trajectories on uncontaminated tasks. Preserve the inspected Qwen holdout as exploratory.

No physical compute or independent validation loss here; step only. Models share Qwen ancestry, historical wall-clock availability unverified, residual draws overlap and may not transfer across sizes. The empirical residual distribution extrapolates from small model continuous errors to large model event probabilities and does not identify latent capabilities. This is a short-horizon confirmation proxy, not advance prediction of genuinely new reasoning. No paid compute requested.
