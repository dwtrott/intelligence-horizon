# Revision 3 review response — 2026-12-08

Status: remediation, not a new claim of intelligence coupling. Review supplied as Intelligence_Horizon_Preprint_v3.pdf, dated Dec 8, snapshot 1ca6e50. Repository inspected at 05a1f4e723a56f491f9e3c1917b61ee9c37c1a52 (PR #8, 703 commits before remediation). Preserve original records; this document supersedes their interpretation where inconsistent.

## Findings and corrective actions

| Review issue | Disposition |
|---|---|
| GLUE planted-effect control fails even at zero noise | Treat existing forecasts as predictive benchmarks only; no causal or equivalence inference. Require a power gate before future observational tests. |
| Lag-one change correlation -0.46 and seed variability | Consistent with noise, not identification of its source. Genuine mean reversion, shared evaluation items and stochastic downstream training can also explain it. Add item-level paired/repeated evaluation and noise-model checks. |
| Reused holdouts and many specifications | Freeze development, calibration, simulation verification and external test units separately. All reanalysis of existing panels is exploratory. |
| Baselines | Require own-history smoothing (including two-point mean), historical drift, persistence and flexible own-state/driver; additive cross terms must precede product terms. Compare nested tuning on training groups only. |
| ElementalTask anomalous flat task | Quarantine for causal interpretation until evaluator and reviewed release are verified. Keep original and excluded-task results; later additive comparison shows product increases MSE 14.2% on all tasks. |
| Architecture claims | Separate observable rank, recurrent state, stored weights, operation counts and hardware measurements. No measured matched-utility LLM savings. |
| Self-referential verification | Re-execution is not independent mathematical verification; report implementation, platform, tolerances and coverage separately. Revision 3 reports independent recomputation of selected results; its companion scripts have not been supplied here. |
| Stale README / dispersed reports | Replace landing status and link this remediation. Preserve historical study folders, do not rewrite raw outputs. |
| Revision 3 is behind current PR | Residual-gating follow-up at 05a1f4e is already executed; gated constrained model has 7.46% higher MSE than ungated constrained at three coefficients; no measured speedup. Update future manuscript rather than claim proposal untested. |

## Required release gates

1. Measurement: pin evaluator, task orientation and item set; check answer formatting, item-paired uncertainty, repeated evaluation vs between-seed variation, missingness and time alignment. A serial correlation diagnostic alone is not a noise estimate. Report minimum practically meaningful change and uncertainty.
2. Sensitivity: predeclare target estimand, alternative family, effect size, independent simulation seeds, false-positive threshold and power target. Run null and planted alternatives through the identical frozen fitting/scoring pipeline, including transfer split and tuning. Report binomial Monte Carlo intervals; require upper false-positive bound <=0.05 and lower power bound >=0.80 at the declared meaningful effect, or mark insensitive/inconclusive. A positive control based on a different pipeline cannot validate an old test.
3. Real external test: use new whole-run/family holdout after sensitivity and model selection; preserve chronology and fit preprocessing on training only; report paired group uncertainty and all baselines. Distinguish forecast skill from causal inference. Score changes are not bifurcations.
4. Selective intervention: from common checkpoints randomize targeted and sham updates with matched data order, token budget and hyperparameters. Verify own-state, measurement and driver exclusion, record spillover, independent seeds and signed responses at multiple delays. No paid compute without approval.
5. Criticality: verify equilibrium or periodic orbit, local derivative uncertainty, crossing transversality and nonlinear nondegeneracy. Otherwise use finite-time variational responses.
6. Reduction: compare standalone models at equal utility and measured hardware workload, charge teacher, search, consolidation, encoding/decoding and verification. Include scratch, conventional pruning and distillation. No claims based solely on benchmark rank or operation proxies.

## Open blockers

No reviewed ElementalTask archive or evaluator verification, no repeated item-level GLUE measurements, no fresh selective LLM intervention, no matched hardware benchmark. Review companion code not available as part of uploaded PDF. Existing GLUE positive-control failure is reported by revision 3; not independently rerun in this remediation. Bibliography/authorship/disclosure and complete archive audit remain open. Do not resume hourly exploratory research without explicit user request.

## References

- [GLUE study](../2026-12-07-glue-corpus-transfer/findings.md)
- [ElementalTask](../2026-12-08-elemental-pilot/findings.md)
- [Residual gating](../2026-12-08-residual-gating/findings.md)
- Revision 3, sections 3, 7 and Appendix A.
