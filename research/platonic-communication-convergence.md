# Platonic representation and communication convergence

Research note — 2026-12-08

## Foundations
- Foerster et al. (2016), Learning to Communicate with Deep Multi-Agent Reinforcement Learning, https://arxiv.org/abs/1605.06676. Learned communication protocols precede transformers.
- Huh et al. (2024), The Platonic Representation Hypothesis, https://arxiv.org/abs/2405.07987. Motivates cross-model representational convergence.
- Plato's Key (Stanford Hazy Research, reported November 2026): candidate foundational follow-on work on cross-model activation alignment by rotation and global scaling. Full bibliographic metadata and quantitative claims require primary-source verification before citation in a manuscript.

## Hypothesis
Increasing capability may induce shared representational geometry, up to transformations, which in turn may facilitate communication between independently trained models without shared protocol training. This is distinct from established emergent communication among jointly trained agents.

## Proposed tests
1. Fit orthogonal Procrustes and scaled orthogonal maps on paired activations; evaluate on held-out concepts, domains and models. Compare random, shuffled, linear and nonlinear baselines.
2. Measure cycle consistency and functional transfer, not merely geometric similarity.
3. Test independently trained senders and receivers on randomized messages, with no shared decoding key; compare explicit decoding prompts against unprompted detection and human-readable baselines. Use blinded scoring, negative controls and held-out model families.
4. Separate common training-data conventions, learned alignment, and genuinely zero-shot interoperability. Measure accuracy, communication cost and uncertainty across capability levels.

## Limits
Representational alignment does not establish spontaneous communication, intentional concealment, consciousness, or a universal intelligence geometry. Anecdotal image-encoding demonstrations are motivation, not validated evidence. No new experimental results are claimed here.
