# CrystalCoder loss-coordinate provenance gate (2026-12-03 UTC)

Continue #1 / #2 without scoring the frozen Phase 2 split (36/23). The published checkpoints agree with cumulative evaluation steps, but the sampled Phase 2 training-loss log terminates near 265785 rather than 294108. Before any loss join:
- Retrieve the upstream repository tree and relevant pretrain configuration fields from an immutable Git revision. Record batch size, sequence length, step limits, checkpoint cadence, and revision; distinguish configured from realized compute.
- Retrieve public W&B run metadata for the three training and three major-phase evaluation runs. Retain only configuration field names, numeric schedule/coordinate fields and summary metric names (not benchmark scores). Request joint histories of explicit training-step fields, when present, with logging steps. Record whether the mapping is single-valued and its range; do not infer a mapping from endpoints, nearest time, or ordinal position.
- Do not treat training objective loss as validation CE. Require source-backed identity and origin availability for any future full backtest. Do not change the frozen split, exclude unsupported origins, or inspect numerical benchmark outcomes in this gate.
- Public CPU CI only, no new inference, no paid compute. Acquisition failure is an archived negative result.
