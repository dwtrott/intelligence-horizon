# Intelligence Horizon figures

Each figure is a downloadable, editable SVG. Every plot rebuilds from the committed data and report tables; no download, model run, or paid compute is needed.

## 1. Llama format and accuracy

All 13 checkpoints per arm. The solid curve measures strict accuracy, the dashed curve shows the share with the expected marker, and the dotted curve is accuracy conditional on the marker. The shaded region treats marked grades as valid and leaves unboxed correctness unknown. [Source notes](../results/llama_format_trajectory_notes.md) · [Download SVG](01-llama-format.svg)

![1. Llama format and accuracy](01-llama-format.svg)

## 2. Llama velocity and acceleration

Nine trailing-window estimates per arm and per derivative. Every identification range includes zero. These are not confidence intervals. [Source notes](../results/llama_format_trajectory_notes.md) · [Download SVG](02-llama-derivatives.svg)

![2. Llama velocity and acceleration](02-llama-derivatives.svg)

## 3. Llama score decomposition

Marker coverage accounts descriptively for 11.37 of the inverted-label run’s 16.4 percentage-point strict-score gain. The endpoint identification range includes zero; neither calculation identifies a causal effect. [Source notes](../results/llama_format_trajectory_notes.md) · [Download SVG](03-llama-score-decomposition.svg)

![3. Llama score decomposition](03-llama-score-decomposition.svg)

## 4. Forecast benchmarks

Nine selected archived evaluations against an explicit baseline in each panel. Values are log-loss differences, not comparable absolute capability scores; panel scales differ. The Open-Sci history mean is a retrospective baseline, and the PreMem comparison is exploratory. [Source notes](../results/README.md) · [Download SVG](04-forecast-benchmarks.svg)

![4. Forecast benchmarks](04-forecast-benchmarks.svg)

## 5. K2-V2 stage scores

Publisher-reported values across five stages. AIME 2025 goes from 53.2% at mid-3 to 46.9% at mid-4. This is a retrospective trajectory, not a projected threshold crossing. [Source notes](../results/k2v2_stage_feasibility.json) · [Download SVG](05-k2-stage-scores.svg)

![5. K2-V2 stage scores](05-k2-stage-scores.svg)

## 6. Qwen scoring sensitivity

Conservative bounds and two feasible perturbations per scenario. This is a hypothetical fixed-model stress test, not a confidence interval or an estimate of observed grading errors. [Source notes](../results/paired_noise_robustness_notes.md) · [Download SVG](06-qwen-scoring-sensitivity.svg)

![6. Qwen scoring sensitivity](06-qwen-scoring-sensitivity.svg)

## 7. Sustained-event support

DataDecide contains no positive trajectories at the two tested thresholds. Qwen gains positive large-model test trajectories but lacks positives in the small-model training split. Neither is a supported event-model fit. [Source notes](../results/one_shot_event_gate_notes.md) · [Download SVG](07-sustained-event-support.svg)

![7. Sustained-event support](07-sustained-event-support.svg)

## Reproduce

From a checkout of this repository, install Matplotlib 3.10.8 and NumPy, then run:

```sh
python -m pip install matplotlib==3.10.8 numpy
python scripts/plot_results.py
```

Figures are regenerated in this directory. The plotting script uses the exact archived JSON values and, for reports whose full outputs are external, the reported tables. Tools and any missing upstream inputs for individual forecasts are listed in their respective reports.
