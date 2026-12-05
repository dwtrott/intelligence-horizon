# Intelligence Horizon

Forecast emerging AI capabilities from predictive loss and prerequisite skills.

## Results and figures

**Latest findings (December 3–5):** [Start here for the new reports and figures](results/README.md), including OLMo2, DataDecide, and the nonlinear coupling and compactification work. The reports are on research branches; the index labels merged research and draft work separately.

- [Results archive by research track](results/README.md): write-ups, data, protocols, and evidence.
- [Figure gallery](figures/README.md): seven downloadable vector figures, with [reproduction code](scripts/plot_results.py).
- [Source revisions and archive scope](results/README.md#archive-and-reproduction) document the four research branches and distinguish completed evaluations from data feasibility checks.

[![Llama MATH-500 benchmark trajectories](figures/01-llama-format.svg)](figures/README.md#1-llama-format-and-accuracy)

The December 3 archive adds the Qwen measurement-sensitivity and threshold-support results, the CrystalCoder pilot, and the MathCAMPS and PreMem reports. These studies do not establish a universal loss or perplexity threshold. Forecast performance is compared only within each evaluation, not across datasets.

## Hypothesis
A model using held-out cross-entropy and prerequisite capability scores predicts future mathematical reasoning performance better than loss-only and loss-plus-compute baselines.

## First experiment
Use public Pythia checkpoints and existing evaluations where available. Record checkpoint, model family, training compute, corpus, tokenizer, loss and evaluation protocol. Use common held-out bits per byte for cross-tokenizer comparisons. Evaluate arithmetic, compositional reasoning and logic as candidate precursors to harder mathematical tasks. Use verified answers and contamination controls. Fit regularized probabilistic models A (loss), B (loss + compute), C (B + prerequisite scores). Split by checkpoint chronology and hold out entire model sizes/families; fit preprocessing and dependency selection only on training data. Never use future checkpoint features. Compare log loss, Brier score and calibration, with clustered uncertainty intervals. Report negative results and missing data.

## Falsification
The hypothesis is unsupported if C fails to improve held-out predictive log loss over B with uncertainty intervals excluding zero improvement, or if gains disappear under family holdout or leakage controls. Distinguish conditional capability forecasts from calendar-time forecasts. No claim of a universal perplexity threshold or intelligence explosion is assumed.

## Status
Held-out checkpoint forecasts and benchmark audits are underway. Across the experiments below, precursor dynamics have not shown a consistent advantage over simple baselines. The results do not establish a universal loss threshold or a sustained jump in reasoning ability.

### Results through December 2, 2026

Lower log loss is better. Each comparison is within its own experiment; the scores are not comparable across rows.

| Experiment | Result | Evidence |
| --- | --- | --- |
| **Pythia · ARC-Challenge (general reasoning proxy)** | Across 105 held-out forecasts, adding precursor scores improved loss plus compute from **0.594564** to **0.594059**. Persistence (carrying forward the current score) did better at **0.593636**. | [Reproduction](https://github.com/dwtrott/intelligence-horizon/actions/runs/46508487644) |
| **Open-Sci · college mathematics** | Across 255 forecasts held out by size, corpus, and time, the loss proxy performed best among the frozen models: **0.583276**, versus **0.584481** with precursor velocity and **0.584457** with curvature. | [Forecast run](https://github.com/dwtrott/intelligence-horizon/actions/runs/46859199088) |
| **Reinforce-Ada · mathematical reasoning** | With recounted binary scores, the best pooled derivative model improved aggregate log loss over the step-only baseline by only **0.000038**. Strictly disjoint forecast windows reversed the comparison. Recounted labels and published pass@1 are kept separate. | [Held-out runs](https://github.com/dwtrott/intelligence-horizon/actions/runs/46790043751) · [Score provenance](https://github.com/dwtrott/intelligence-horizon/actions/runs/46781477376) |
| **Llama · MATH-500 scoring audit** | In the inverted arm, **11.37 percentage points** of a **16.4-point** strict-score gain were associated with more responses carrying the expected boxed-answer marker. This is descriptive, not causal. If marked-output publisher grades are taken as valid and unboxed correctness is left unknown, the bounds include zero for the endpoint gain and every estimated velocity and acceleration. | [Methods and bounds](https://github.com/dwtrott/intelligence-horizon/blob/6816d2e2486864571ac80b87ada5f61912410657/results/llama_format_trajectory_notes.md) · [Audit run](https://github.com/dwtrott/intelligence-horizon/actions/runs/46882641424) |

**Next checks:** Blindly regrade a prespecified sample of unboxed answers and inspect boxed answers where graders disagree. Then test the forecast on an independent model family with repeated easier and harder math evaluations and comparable loss and compute. These experiments support conditional forecasts about training checkpoints, not dates on the calendar.

[Browse the archived results](https://github.com/dwtrott/intelligence-horizon/tree/6816d2e2486864571ac80b87ada5f61912410657/results) · [Research code and review in PR #2](https://github.com/dwtrott/intelligence-horizon/pull/2)
