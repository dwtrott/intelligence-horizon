# Intelligence Horizon results archive

The published analyses, including negative results and checks that blocked further fitting. Start here or open the [figure gallery](../figures/README.md). In the comparisons below, lower log loss is better. Exploratory analyses are not independent confirmations.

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

This snapshot combines the result files, analysis scripts, protocols, input tables, and research notes from four public branch revisions. The existing main workflow is unchanged. Historical research workflows stay in their pinned revisions; a link to an old CI artifact is not a promise that the hosting service still retains it. The two Pythia collectors remain distinct: the main workflow keeps its original collector, and [the pinned-checkout collector](../scripts/collect_pythia_pinned.py) is preserved separately.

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

