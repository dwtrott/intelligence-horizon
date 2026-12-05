# Intelligence Horizon results archive

The published analyses, including negative results and checks that blocked further fitting. Start here or open the [figure gallery](../figures/README.md). In the comparisons below, lower log loss is better. Exploratory analyses are not independent confirmations.

## December 3–5 research updates

The newer files are **on GitHub, but not on `main`**. [PR #7](https://github.com/dwtrott/intelligence-horizon/pull/7) merged into `research/mathcamps-score-blind` on December 4 at 8:39 p.m. ET. [PR #8](https://github.com/dwtrott/intelligence-horizon/pull/8) is a draft on `research/delay-observability`, indexed through December 5 at 1:38 p.m. ET. See [the live changed-files list](https://github.com/dwtrott/intelligence-horizon/pull/8/files) for any later pushes. The links below pin the inspected snapshots; they do not imply draft work has merged or that theoretical examples are empirical LLM results.

| Study | Report and figure | Takeaway |
| --- | --- | --- |
| OLMo2-13B · MATH-500 | [Findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/results/olmo2_math_generation_verified.md) · [SVG](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/results/olmo2_math_generation_contrasts.svg) | Historical mean beat every fitted model on 28 held-out origins from one trajectory. The small incremental raw-velocity gain was inconclusive. |
| DataDecide · college math | [Findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/results/datadecide_math_controlled_notes.md) · [SVG](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/results/datadecide_math_controlled_contrasts.svg) | Historical mean beat the fitted models across 117 held-out forecast origins. Adding velocity or acceleration to the controls did not improve aggregate log loss. |
| Coupled capability models and compactification | [Findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-compactification/theory-and-findings.md) · [SVG](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-compactification/support.svg) | An equitable partition preserves interacting modes in the specified symmetric toy system. This is a mathematical result about that system, not evidence for a smaller LLM architecture. |
| Delay observability | [Findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-04-delay-observability/findings.md) · [SVG](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-04-delay-observability/results.svg) | Exact latent-state reconstruction becomes ill-conditioned near the toy model’s transition. The exploratory transfer did not show a robust advantage over simpler forecasts. |
| Pythia · corpus and size transfer | [Findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-pythia-corpus-transfer/findings.md) · [SVG](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-pythia-corpus-transfer/results.svg) | Persistence beat the nonlinear model on point error at all three held-out sizes. This tests forecasting, not whether causal coupling exists. |
| Switching stability and unseen-size transfer | [Findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-unseen-size-switching/findings.md) · [SVG](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-unseen-size-switching/results.svg) | The toy model has an exact worst-case switching threshold and a schedule-dependent reduction. No measured LLM stability threshold or architecture reduction is established. |
| Basin fidelity | [Findings](https://github.com/dwtrott/intelligence-horizon/blob/84b702aceb03879bf2451b590b9c0968051e77b7/research/2026-12-05-basin-fidelity/findings.md) · [SVG](https://github.com/dwtrott/intelligence-horizon/blob/84b702aceb03879bf2451b590b9c0968051e77b7/research/2026-12-05-basin-fidelity/results.svg) | A decaying hidden difference can still change the eventual outcome in the toy model. On reused Pythia scores, every event calibrator reverted to the same constant forecast. |
| Basin separator and rank-one inputs | [Findings](https://github.com/dwtrott/intelligence-horizon/blob/84b702aceb03879bf2451b590b9c0968051e77b7/research/2026-12-05-basin-separator/findings.md) · [SVG](https://github.com/dwtrott/intelligence-horizon/blob/84b702aceb03879bf2451b590b9c0968051e77b7/research/2026-12-05-basin-separator/results.svg) | The toy separator shifts quadratically. In exploratory transfer, rank-one cross-capability inputs cut error by 42.71% versus the full nonlinear forecast but lost to persistence in all four held-out family folds. The improvement over the full nonlinear model [reversed under a changed protocol](https://github.com/dwtrott/intelligence-horizon/blob/ac2665e3490f1562dd350931643b2aca26684a58/research/2026-12-05-symmetry-and-shrinkage/findings.md). |
| Exchange symmetry and nested shrinkage | [Findings](https://github.com/dwtrott/intelligence-horizon/blob/ac2665e3490f1562dd350931643b2aca26684a58/research/2026-12-05-symmetry-and-shrinkage/findings.md) · [SVG](https://github.com/dwtrott/intelligence-horizon/blob/ac2665e3490f1562dd350931643b2aca26684a58/research/2026-12-05-symmetry-and-shrinkage/results.svg) | Swapping self and cross coupling leaves passive aggregate observations identical in the toy model. In a rerun on the same benchmark panel with changed history and nested tuning, rank one lost to full nonlinear, and persistence won all three aggregate forecasting metrics. |
| Signed-pulse identification | [Findings](https://github.com/dwtrott/intelligence-horizon/blob/1608513920ecddbc10dd0265296168ba89919f16/research/2026-12-05-signed-echo/findings.md) · [SVG](https://github.com/dwtrott/intelligence-horizon/blob/1608513920ecddbc10dd0265296168ba89919f16/research/2026-12-05-signed-echo/results.svg) | Paired interventions distinguish two toy systems that passive averages cannot. In an exploratory curriculum-order forecast, historical cell means beat the fitted models. |
| TaskWeb · task transfer across model families | [Findings](https://github.com/dwtrott/intelligence-horizon/blob/1608513920ecddbc10dd0265296168ba89919f16/research/2026-12-05-transfer-operator/findings.md) · [SVG](https://github.com/dwtrott/intelligence-horizon/blob/1608513920ecddbc10dd0265296168ba89919f16/research/2026-12-05-transfer-operator/results.svg) | The pooled historical rate beat fitted models on mean squared probability error in the whole-family holdouts. Transfer scores do not identify a dynamical coupling or criticality. |
| TaskWeb · within-setting calibration | [Findings](https://github.com/dwtrott/intelligence-horizon/blob/2869e6ee9c518235f225183b3f2ffc0ad7759097/research/2026-12-05-curvature-and-calibration/findings.md) · [Forecast SVG](https://github.com/dwtrott/intelligence-horizon/blob/2869e6ee9c518235f225183b3f2ffc0ad7759097/research/2026-12-05-curvature-and-calibration/results.svg) · [Toy dynamics SVG](https://github.com/dwtrott/intelligence-horizon/blob/2869e6ee9c518235f225183b3f2ffc0ad7759097/research/2026-12-05-curvature-and-calibration/critical.svg) | With calibration data from the same setting, flexible main effects slightly beat the added nonlinear term in aggregate. The separate toy map has a transition even though first-order cross response at the zero equilibrium vanishes. |

[Full December 3–5 write-up and figure index](#complete-december-research-index) · [Original seven-figure gallery](../figures/README.md)

## December 3 archive

| Research track | Start here | What the evidence says |
| --- | --- | --- |
| Pythia and ARC-Challenge | [Baseline forecast](ci_full_panel.json), [dynamics](dynamics_notes.md) | Adding precursor levels helped over loss plus compute, but did not beat persistence. ARC-Challenge is a general-reasoning proxy. |
| DataDecide and K2-V2 | [DataDecide support](ci_datadecide_emergence.json), [K2 trajectory](ci_k2v2_stage_feasibility.json) | DataDecide lacks positive sustained events in the tested splits; K2-V2 is a single published trajectory with a mid-4 dip. |
| Open-Sci and OLMo | [Open-Sci math](open_sci_v02_math_forecast_notes.md), [OLMo proxy](olmo_proxy_backtest_notes.md), [OLMo RL coordinates](olmo_rl_math_coordinate_gate_and_calibration.md) | Added dynamics did not lead the frozen Open-Sci college-math forecasts; a retrospective historical average did better than the loss proxy on the same evaluation. In the OLMo proxy backtest, persistence beat the fitted models. |
| Reinforce-Ada | [Raw held-out](ada_raw_heldout_verified.md), [score provenance](ada_raw_provenance_notes.md), [item cross-fitting](ada_item_crossfit_notes.md) | The pooled derivative edge over step was tiny and reversed on strictly disjoint windows. Published pass@1 and recounted binary labels should not be mixed. |
| DAPO, Smol, and ZGCM | [DAPO](dapo_math_forecast_notes.md), [Smol attention](smol_delayed_mixture_notes.md), [Smol learning-rate transfer](smol_lr_transfer_notes.md), [ZGCM](zgcm_verified_replication.md) | DAPO and Smol give strong simple-baseline checks; ZGCM gives a setting-specific velocity result, not a universal derivative advantage. |
| Llama · MATH-500 | [Measurement audit](llama_format_trajectory_notes.md), [derivative bounds](llama_format_identification.json), [forecast projection](partial_identification_projection_notes.md) | Part of the strict-score gain tracks answer format. Unknown unboxed correctness leaves the sign of the change and of every estimated derivative unresolved under the stated assumptions. |
| Qwen · One-Shot | [Transfer](one_shot_math_transfer_notes.md), [scoring sensitivity](paired_noise_robustness_notes.md), [event gate](one_shot_event_gate_notes.md), [first observed crossing](../reports/one_shot_first_passage_findings.md) | A small velocity edge can reverse under modest hypothetical score shifts; the frozen event split had no positive training trajectories. |
| CrystalCoder | [Loss and geometry](crystal_loss_and_geometry_notes.md), [rounded-score pilot](../reports/crystal_rounded_pilot_findings.md), [independent refit](../reports/crystal_independent_refit.md) | The rounded-score checkpoint-order pilot executed; persistence was best on log loss. That does not resolve loss alignment or prove cross-family transfer. |
| MathCAMPS, PreMem, and Olmicro | [MathCAMPS gate](../reports/mathcamps_score_blind_findings.md), [PreMem transfer](../reports/premem_three_point_findings.md), [horizon diagnostic and Olmicro feasibility](../reports/premem_horizon_and_olmicro_findings.md) | MathCAMPS was a coverage check, not a fit. PreMem's derivative differences are exploratory, with few independent held-out runs. Olmicro remains a feasibility lead. |

## Archive and reproduction

This snapshot combines the result files, analysis scripts, protocols, input tables, and research notes from four pinned branch revisions. That archive commit did not change the main workflow. Historical research workflows stay in their pinned revisions; a link to an old CI artifact is not a promise that the hosting service still retains it. The two Pythia collectors remain distinct: the main workflow keeps its original collector, and [the pinned-checkout collector](../scripts/collect_pythia_pinned.py) is preserved separately.

- [first-backtest](https://github.com/dwtrott/intelligence-horizon/tree/f22207197b27a250fd52f494e78ec736463c5cb4) — `f22207197b27a250fd52f494e78ec736463c5cb4`
- [crystal-rounded-units](https://github.com/dwtrott/intelligence-horizon/tree/f64fdfdf7ea6389f0ad7398b61f659d3b0984fbf) — `f64fdfdf7ea6389f0ad7398b61f659d3b0984fbf`
- [mathcamps-score-blind](https://github.com/dwtrott/intelligence-horizon/tree/517fe816ce9e36d629cee36fb2f28662f3485c64) — `517fe816ce9e36d629cee36fb2f28662f3485c64`
- [premem-three-point](https://github.com/dwtrott/intelligence-horizon/tree/d4e8cb123ecfd0baa68dca2d3ffc1322ae9abcd9) — `d4e8cb123ecfd0baa68dca2d3ffc1322ae9abcd9`

## Complete result and report index

### Results

- [`ada_coverage_verified.json`](ada_coverage_verified.json)
- [`ada_item_crossfit_notes.md`](ada_item_crossfit_notes.md)
- [`ada_item_emergence_audit_notes.md`](ada_item_emergence_audit_notes.md)
- [`ada_item_motion.json`](ada_item_motion.json)
- [`ada_item_motion_notes.md`](ada_item_motion_notes.md)
- [`ada_item_pair_diagnostics_notes.md`](ada_item_pair_diagnostics_notes.md)
- [`ada_item_transfer_notes.md`](ada_item_transfer_notes.md)
- [`ada_math_backtest_notes.md`](ada_math_backtest_notes.md)
- [`ada_math_verification_and_compute_audit.md`](ada_math_verification_and_compute_audit.md)
- [`ada_motion_uncertainty.json`](ada_motion_uncertainty.json)
- [`ada_raw_frozen_fit.json`](ada_raw_frozen_fit.json)
- [`ada_raw_heldout_verified.md`](ada_raw_heldout_verified.md)
- [`ada_raw_provenance_notes.md`](ada_raw_provenance_notes.md)
- [`ada_shape_transfer_notes.md`](ada_shape_transfer_notes.md)
- [`archived_dynamics.json`](archived_dynamics.json)
- [`archived_pilot.json`](archived_pilot.json)
- [`averaged_history_math_notes.md`](averaged_history_math_notes.md)
- [`baseline_specificity_notes.md`](baseline_specificity_notes.md)
- [`baseline_specificity_protocol.md`](baseline_specificity_protocol.md)
- [`cadence_factorial_notes.md`](cadence_factorial_notes.md)
- [`cadence_factorial_protocol.md`](cadence_factorial_protocol.md)
- [`ci_datadecide_emergence.json`](ci_datadecide_emergence.json)
- [`ci_datadecide_external.json`](ci_datadecide_external.json)
- [`ci_full_dynamics.json`](ci_full_dynamics.json)
- [`ci_full_panel.json`](ci_full_panel.json)
- [`ci_k2v2_stage_feasibility.json`](ci_k2v2_stage_feasibility.json)
- [`ci_olmo_proxy_backtest.json`](ci_olmo_proxy_backtest.json)
- [`ci_olmo_sampled_coverage.json`](ci_olmo_sampled_coverage.json)
- [`conditional_prerequisites_notes.md`](conditional_prerequisites_notes.md)
- [`control_support_audit_notes.md`](control_support_audit_notes.md)
- [`coverage_aware_derivative.json`](coverage_aware_derivative.json)
- [`coverage_aware_derivative_notes.md`](coverage_aware_derivative_notes.md)
- [`cross_domain_control_notes.md`](cross_domain_control_notes.md)
- [`cross_domain_noise_notes.md`](cross_domain_noise_notes.md)
- [`cross_domain_noise_protocol.md`](cross_domain_noise_protocol.md)
- [`cross_family_transfer_ci_and_next_data.md`](cross_family_transfer_ci_and_next_data.md)
- [`cross_family_transfer_notes.md`](cross_family_transfer_notes.md)
- [`cross_family_transfer_protocol.md`](cross_family_transfer_protocol.md)
- [`crystal_checkpoint_and_derivative_sensitivity_notes.md`](crystal_checkpoint_and_derivative_sensitivity_notes.md)
- [`crystal_curvature_and_unit_gate_notes.md`](crystal_curvature_and_unit_gate_notes.md)
- [`crystal_independent_refit.json`](crystal_independent_refit.json)
- [`crystal_loss_and_geometry_notes.md`](crystal_loss_and_geometry_notes.md)
- [`crystal_loss_provenance.json`](crystal_loss_provenance.json)
- [`crystal_rounded_executed_archive.json`](crystal_rounded_executed_archive.json)
- [`crystal_strict_unit_rejection.json`](crystal_strict_unit_rejection.json)
- [`dapo_distribution_shape_notes.md`](dapo_distribution_shape_notes.md)
- [`dapo_math_forecast_notes.md`](dapo_math_forecast_notes.md)
- [`dapo_math_frozen_protocol.md`](dapo_math_frozen_protocol.md)
- [`dapo_shape_specificity_notes.md`](dapo_shape_specificity_notes.md)
- [`dapo_sustained_emergence_notes.md`](dapo_sustained_emergence_notes.md)
- [`dapo_sustained_emergence_protocol.md`](dapo_sustained_emergence_protocol.md)
- [`datadecide_inventory_verified.md`](datadecide_inventory_verified.md)
- [`dynamic_loss_control_notes.md`](dynamic_loss_control_notes.md)
- [`dynamics_notes.md`](dynamics_notes.md)
- [`external_validation_protocol.md`](external_validation_protocol.md)
- [`grpo_cross_family_metadata.json`](grpo_cross_family_metadata.json)
- [`k2v2_stage_feasibility.json`](k2v2_stage_feasibility.json)
- [`llama_format_identification.json`](llama_format_identification.json)
- [`llama_format_trajectory.json`](llama_format_trajectory.json)
- [`llama_format_trajectory_notes.md`](llama_format_trajectory_notes.md)
- [`llama_guided_math500_baselines.json`](llama_guided_math500_baselines.json)
- [`llama_guided_math500_notes.md`](llama_guided_math500_notes.md)
- [`llama_inverted_endpoint_audit.json`](llama_inverted_endpoint_audit.json)
- [`mathcamps_score_blind_metadata.json`](mathcamps_score_blind_metadata.json)
- [`olmicro_recipe_inventory.json`](olmicro_recipe_inventory.json)
- [`olmo_checkpoint_alignment.md`](olmo_checkpoint_alignment.md)
- [`olmo_common_support_notes.md`](olmo_common_support_notes.md)
- [`olmo_proxy_backtest_notes.md`](olmo_proxy_backtest_notes.md)
- [`olmo_proxy_split_manifest.json`](olmo_proxy_split_manifest.json)
- [`olmo_public_inventory_notes.md`](olmo_public_inventory_notes.md)
- [`olmo_residual_notes.md`](olmo_residual_notes.md)
- [`olmo_rl_logger_trace.md`](olmo_rl_logger_trace.md)
- [`olmo_rl_math_coordinate_gate_and_calibration.md`](olmo_rl_math_coordinate_gate_and_calibration.md)
- [`olmo_rl_metadata_notes.md`](olmo_rl_metadata_notes.md)
- [`one_shot_coordinate_gate_notes.md`](one_shot_coordinate_gate_notes.md)
- [`one_shot_event_gate.json`](one_shot_event_gate.json)
- [`one_shot_event_gate_notes.md`](one_shot_event_gate_notes.md)
- [`one_shot_math_transfer_notes.md`](one_shot_math_transfer_notes.md)
- [`one_shot_path_forecast_findings.md`](one_shot_path_forecast_findings.md)
- [`one_shot_path_forecast_protocol.md`](one_shot_path_forecast_protocol.md)
- [`one_shot_sustained_event_gate_protocol.md`](one_shot_sustained_event_gate_protocol.md)
- [`open_sci_inventory_notes.md`](open_sci_inventory_notes.md)
- [`open_sci_schema_and_v02.md`](open_sci_schema_and_v02.md)
- [`open_sci_v02_forecast_notes.md`](open_sci_v02_forecast_notes.md)
- [`open_sci_v02_math_forecast_notes.md`](open_sci_v02_math_forecast_notes.md)
- [`paired_noise_robustness_notes.md`](paired_noise_robustness_notes.md)
- [`partial_identification_projection.csv`](partial_identification_projection.csv)
- [`partial_identification_projection_notes.md`](partial_identification_projection_notes.md)
- [`premem_archive_manifest.json`](premem_archive_manifest.json)
- [`premem_checkpoint_support.json`](premem_checkpoint_support.json)
- [`premem_horizon_diagnostic.json`](premem_horizon_diagnostic.json)
- [`premem_subsample_and_format_audit.json`](premem_subsample_and_format_audit.json)
- [`premem_three_point_train_gate.json`](premem_three_point_train_gate.json)
- [`prequential_calibration_notes.md`](prequential_calibration_notes.md)
- [`reasoning_artifact_audit_notes.md`](reasoning_artifact_audit_notes.md)
- [`reasoning_coordinate_recovery_notes.md`](reasoning_coordinate_recovery_notes.md)
- [`reinforce_ada_external_protocol.md`](reinforce_ada_external_protocol.md)
- [`reinforce_ada_frozen_manifest.json`](reinforce_ada_frozen_manifest.json)
- [`smol_attention_verified.json`](smol_attention_verified.json)
- [`smol_delayed_mixture_notes.md`](smol_delayed_mixture_notes.md)
- [`smol_derivative_geometry_notes.md`](smol_derivative_geometry_notes.md)
- [`smol_lr_transfer_notes.md`](smol_lr_transfer_notes.md)
- [`smol_schema_verified.json`](smol_schema_verified.json)
- [`support_aware_transfer_notes.md`](support_aware_transfer_notes.md)
- [`support_aware_transfer_protocol.md`](support_aware_transfer_protocol.md)
- [`zgcm_coverage_and_olmo_ci_notes.md`](zgcm_coverage_and_olmo_ci_notes.md)
- [`zgcm_frozen_manifest.json`](zgcm_frozen_manifest.json)
- [`zgcm_rolling_selection_notes.md`](zgcm_rolling_selection_notes.md)
- [`zgcm_verified_replication.md`](zgcm_verified_replication.md)

### Reports

- [`crystal_independent_refit.md`](../reports/crystal_independent_refit.md)
- [`crystal_rounded_pilot_findings.md`](../reports/crystal_rounded_pilot_findings.md)
- [`mathcamps_score_blind_findings.md`](../reports/mathcamps_score_blind_findings.md)
- [`one_shot_entry_diagnostic_findings.md`](../reports/one_shot_entry_diagnostic_findings.md)
- [`one_shot_first_passage_findings.md`](../reports/one_shot_first_passage_findings.md)
- [`premem_checkpoint_gate_findings.md`](../reports/premem_checkpoint_gate_findings.md)
- [`premem_horizon_and_olmicro_findings.md`](../reports/premem_horizon_and_olmicro_findings.md)
- [`premem_three_point_findings.md`](../reports/premem_three_point_findings.md)

## Complete December research index

Each directory also contains supporting data, protocols or reproduction scripts where available. See the six selected studies above for interpretation and limits.

### Research branch snapshot (merged to research branch, not main)

[Browse the pinned branch](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6) · [DataDecide joint residual factors](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/results/datadecide_joint_residual_factor.md) · [factor contrasts SVG](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/results/datadecide_joint_factor_contrasts.svg) · [DataDecide latent sensitivity](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/results/datadecide_latent_sensitivity.md)

| Date and research directory | Write-ups | Figures |
| --- | --- | --- |
| 2026-12-03 · [compactification](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-compactification) | [theory and findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-compactification/theory-and-findings.md) | [support](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-compactification/support.svg) |
| 2026-12-03 · [critical schur](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-critical-schur) | [theory](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-critical-schur/theory.md) | [sweep](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-critical-schur/sweep.svg) |
| 2026-12-03 · [intervention closure](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-intervention-closure) | [theory and findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-intervention-closure/theory-and-findings.md) | [matched](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-intervention-closure/matched.svg) |
| 2026-12-03 · [memory moments](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-memory-moments) | [theory](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-memory-moments/theory.md) | [sweep](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-memory-moments/sweep.svg) |
| 2026-12-03 · [nonlinear](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-nonlinear) | [theory and findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-nonlinear/theory-and-findings.md) | [interaction accuracy](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-nonlinear/interaction-accuracy.svg) |
| 2026-12-03 · [overlap](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-overlap) | [theory and findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-overlap/theory-and-findings.md) | [interaction](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-overlap/interaction.svg) |
| 2026-12-03 · [polypythias](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-polypythias) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-polypythias/findings.md) · [geometry findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-polypythias/geometry-findings.md) · [identity findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-polypythias/identity-findings.md) | [coverage](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-polypythias/coverage.svg) · [full inventory](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-polypythias/full-inventory.svg) · [geometry coverage](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-polypythias/geometry-coverage.svg) · [identity](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-polypythias/identity.svg) |
| 2026-12-03 · [relative response](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-relative-response) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-relative-response/findings.md) | [relative](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-03-relative-response/relative.svg) |
| 2026-12-04 · [cooperative loops](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-cooperative-loops) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-cooperative-loops/findings.md) | [sampled results](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-cooperative-loops/sampled-results.svg) |
| 2026-12-04 · [curriculum switching](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-curriculum-switching) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-curriculum-switching/findings.md) | [order transfer](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-curriculum-switching/order-transfer.svg) · [switching](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-curriculum-switching/switching.svg) |
| 2026-12-04 · [excitation stability](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-excitation-stability) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-excitation-stability/findings.md) | [excitation](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-excitation-stability/excitation.svg) |
| 2026-12-04 · [frequency response](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-frequency-response) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-frequency-response/findings.md) | [transfer sampled](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-frequency-response/transfer-sampled.svg) |
| 2026-12-04 · [hysteresis reset](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-hysteresis-reset) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-hysteresis-reset/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-hysteresis-reset/results.svg) |
| 2026-12-04 · [mass correction](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-mass-correction) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-mass-correction/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-mass-correction/results.svg) |
| 2026-12-04 · [matched contrasts](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-matched-contrasts) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-matched-contrasts/findings.md) | [forecast](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-matched-contrasts/forecast.svg) |
| 2026-12-04 · [merge grid](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-merge-grid) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-merge-grid/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-merge-grid/results.svg) |
| 2026-12-04 · [mixed training transfer](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-mixed-training-transfer) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-mixed-training-transfer/findings.md) | [forecast](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-mixed-training-transfer/forecast.svg) · [trajectories](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-mixed-training-transfer/trajectories.svg) |
| 2026-12-04 · [nonlinear slaving](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-nonlinear-slaving) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-nonlinear-slaving/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-nonlinear-slaving/results.svg) |
| 2026-12-04 · [order bounds](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-order-bounds) | [contour findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-order-bounds/contour-findings.md) · [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-order-bounds/findings.md) | [order](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-order-bounds/order.svg) |
| 2026-12-04 · [oscillatory closure](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-oscillatory-closure) | [theory](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-oscillatory-closure/theory.md) | [sweep](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-oscillatory-closure/sweep.svg) |
| 2026-12-04 · [polypythias syntax](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-polypythias-syntax) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-polypythias-syntax/findings.md) | [forecast](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-polypythias-syntax/forecast.svg) |
| 2026-12-04 · [pulse kernel](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-pulse-kernel) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-pulse-kernel/findings.md) | [pulse](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-pulse-kernel/pulse.svg) |
| 2026-12-04 · [quintic transition](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-quintic-transition) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-quintic-transition/findings.md) | [quintic](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-quintic-transition/quintic.svg) |
| 2026-12-04 · [response rank](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-response-rank) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-response-rank/findings.md) | [forecast](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-response-rank/forecast.svg) |
| 2026-12-04 · [second order response](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-second-order-response) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-second-order-response/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-second-order-response/results.svg) |
| 2026-12-04 · [sequential personalization](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-sequential-personalization) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-sequential-personalization/findings.md) | [forecast](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-sequential-personalization/forecast.svg) · [rank](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-sequential-personalization/rank.svg) |
| 2026-12-04 · [stability response](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-stability-response) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-stability-response/findings.md) | [branch sampled](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-stability-response/branch-sampled.svg) · [response sampled](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-stability-response/response-sampled.svg) |
| 2026-12-04 · [switched rollout](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-switched-rollout) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-switched-rollout/findings.md) | [critical sampled](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-switched-rollout/critical-sampled.svg) · [rollout](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-switched-rollout/rollout.svg) |
| 2026-12-04 · [tricritical fold](https://github.com/dwtrott/intelligence-horizon/tree/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-tricritical-fold) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-tricritical-fold/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c91677881322015cdf84d092b020e8aec14e5de6/research/2026-12-04-tricritical-fold/results.svg) |

### Draft PR #8 snapshot

[Browse the pinned branch](https://github.com/dwtrott/intelligence-horizon/tree/c6ced7a24e781db852f000a67181cbd9216c7b80)

| Date and research directory | Write-ups | Figures |
| --- | --- | --- |
| 2026-12-04 · [conditional identification](https://github.com/dwtrott/intelligence-horizon/tree/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-04-conditional-identification) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-04-conditional-identification/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-04-conditional-identification/results.svg) |
| 2026-12-04 · [delay observability](https://github.com/dwtrott/intelligence-horizon/tree/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-04-delay-observability) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-04-delay-observability/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-04-delay-observability/results.svg) |
| 2026-12-04 · [fluid pretraining](https://github.com/dwtrott/intelligence-horizon/tree/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-04-fluid-pretraining) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-04-fluid-pretraining/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-04-fluid-pretraining/results.svg) |
| 2026-12-04 · [intervention fidelity](https://github.com/dwtrott/intelligence-horizon/tree/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-04-intervention-fidelity) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-04-intervention-fidelity/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-04-intervention-fidelity/results.svg) |
| 2026-12-05 · [basin fidelity](https://github.com/dwtrott/intelligence-horizon/tree/84b702aceb03879bf2451b590b9c0968051e77b7/research/2026-12-05-basin-fidelity) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/84b702aceb03879bf2451b590b9c0968051e77b7/research/2026-12-05-basin-fidelity/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/84b702aceb03879bf2451b590b9c0968051e77b7/research/2026-12-05-basin-fidelity/results.svg) |
| 2026-12-05 · [basin separator](https://github.com/dwtrott/intelligence-horizon/tree/84b702aceb03879bf2451b590b9c0968051e77b7/research/2026-12-05-basin-separator) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/84b702aceb03879bf2451b590b9c0968051e77b7/research/2026-12-05-basin-separator/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/84b702aceb03879bf2451b590b9c0968051e77b7/research/2026-12-05-basin-separator/results.svg) |
| 2026-12-05 · [biased criticality](https://github.com/dwtrott/intelligence-horizon/tree/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-biased-criticality) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-biased-criticality/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-biased-criticality/results.svg) |
| 2026-12-05 · [critical relaxation](https://github.com/dwtrott/intelligence-horizon/tree/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-critical-relaxation) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-critical-relaxation/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-critical-relaxation/results.svg) |
| 2026-12-05 · [curvature and calibration](https://github.com/dwtrott/intelligence-horizon/tree/2869e6ee9c518235f225183b3f2ffc0ad7759097/research/2026-12-05-curvature-and-calibration) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/2869e6ee9c518235f225183b3f2ffc0ad7759097/research/2026-12-05-curvature-and-calibration/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/2869e6ee9c518235f225183b3f2ffc0ad7759097/research/2026-12-05-curvature-and-calibration/results.svg) · [critical](https://github.com/dwtrott/intelligence-horizon/blob/2869e6ee9c518235f225183b3f2ffc0ad7759097/research/2026-12-05-curvature-and-calibration/critical.svg) |
| 2026-12-05 · [dwell time](https://github.com/dwtrott/intelligence-horizon/tree/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-dwell-time) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-dwell-time/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-dwell-time/results.svg) |
| 2026-12-05 · [feedback loop](https://github.com/dwtrott/intelligence-horizon/tree/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-feedback-loop) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-feedback-loop/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-feedback-loop/results.svg) |
| 2026-12-05 · [measurement coordinates](https://github.com/dwtrott/intelligence-horizon/tree/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-measurement-coordinates) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-measurement-coordinates/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-measurement-coordinates/results.svg) |
| 2026-12-05 · [pythia corpus transfer](https://github.com/dwtrott/intelligence-horizon/tree/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-pythia-corpus-transfer) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-pythia-corpus-transfer/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-pythia-corpus-transfer/results.svg) |
| 2026-12-05 · [signed echo](https://github.com/dwtrott/intelligence-horizon/tree/1608513920ecddbc10dd0265296168ba89919f16/research/2026-12-05-signed-echo) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/1608513920ecddbc10dd0265296168ba89919f16/research/2026-12-05-signed-echo/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/1608513920ecddbc10dd0265296168ba89919f16/research/2026-12-05-signed-echo/results.svg) |
| 2026-12-05 · [stability radius](https://github.com/dwtrott/intelligence-horizon/tree/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-stability-radius) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-stability-radius/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-stability-radius/results.svg) |
| 2026-12-05 · [symmetry and shrinkage](https://github.com/dwtrott/intelligence-horizon/tree/ac2665e3490f1562dd350931643b2aca26684a58/research/2026-12-05-symmetry-and-shrinkage) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/ac2665e3490f1562dd350931643b2aca26684a58/research/2026-12-05-symmetry-and-shrinkage/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/ac2665e3490f1562dd350931643b2aca26684a58/research/2026-12-05-symmetry-and-shrinkage/results.svg) |
| 2026-12-05 · [transfer operator](https://github.com/dwtrott/intelligence-horizon/tree/1608513920ecddbc10dd0265296168ba89919f16/research/2026-12-05-transfer-operator) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/1608513920ecddbc10dd0265296168ba89919f16/research/2026-12-05-transfer-operator/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/1608513920ecddbc10dd0265296168ba89919f16/research/2026-12-05-transfer-operator/results.svg) |
| 2026-12-05 · [unseen size switching](https://github.com/dwtrott/intelligence-horizon/tree/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-unseen-size-switching) | [findings](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-unseen-size-switching/findings.md) | [results](https://github.com/dwtrott/intelligence-horizon/blob/c6ced7a24e781db852f000a67181cbd9216c7b80/research/2026-12-05-unseen-size-switching/results.svg) |
