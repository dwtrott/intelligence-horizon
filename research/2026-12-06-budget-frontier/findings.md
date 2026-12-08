# 2026-12-06 — Architecture-budget frontier: smaller-model superiority is conditional

Continuation of PR #8 at 40fdeaf. Primary protocol frozen at 346a540 before retrieving the remaining metadata and scoring the full pair set. Prior C4 example was already known. Source: Gadre et al., ICLR 2025, https://arxiv.org/abs/2403.08540 and https://github.com/mlfoundations/scaling. Reused 48 archived actual downstream model scores (46 tasks each) and fetched 48 matching metadata files, with distinct source Git blob identifiers recorded. Four sizes, three corpora, four token multipliers. No missing metadata or task scores.

## Exhaustive comparisons

For each same-corpus smaller/larger pair, compare unweighted mean of 46 task scores, strict improvement on every task, and weak Pareto dominance (no losses, >=1 strict improvement). Training compute proxy 6ND, where N is total parameters and D is reported tokens, not measured FLOPs; repeat with nonembedding parameter counts. All pairs are dependent and these are descriptive enumerations, not hypothesis-test sample sizes. Parameter counts are not measured inference FLOPs, throughput, latency, or equal inference budgets. The source configurations are independently trained endpoints, not compression interventions or continuous trajectories.

| Compute proxy | Cap smaller/larger | Minimum ratio | Pairs | Smaller mean-score wins | Mean smaller-minus-larger (pp) |
|---|---:|---:|---:|---:|---:|
| Total parameters x tokens | 1.00 | 0 | 276 | 1 | -3.986 |
| Total parameters x tokens | 1.05 | 0 | 276 | 1 | -3.986 |
| Total parameters x tokens | 1.15 | 0 | 285 | 3 | -3.874 |
| Total parameters x tokens | 1.05 | .8 | 0 | 0 | N/A |
| Total parameters x tokens | 1.15 | .8 | 9 | 2 | -.434 |
| Nonembedding parameters x tokens | 1.00 | .8 | 6 | 0 | -.796 |
| Nonembedding parameters x tokens | 1.05 | .8 | 9 | 2 | -.434 |

Total 288 ordered same-corpus smaller/larger pairs (without budget cap). No strict or weak taskwise dominance among pairs within any listed budget cap. The 276 no-more-total-compute comparisons are not matched: many deliberately cheaper smaller models are compared with much more expensive larger models. Their mean disadvantage is descriptive only. Critically, the planned primary [0.8,1.05] total-compute near-match set is empty, so primary held-task-family selection cannot be performed. No relaxation concealed.

Only total-proxy <=1 mean-score win: RefinedWeb 153,677,376-parameter 8x endpoint vs 411,616,256-parameter 2x endpoint. Smaller 32.02966%, larger 31.80720%, gain +.22247 pp; parameter ratio .37335, token counts 24.588B vs 16.465B, total proxy ratio .55756, nonembedding proxy ratio .51704. Wins 22 tasks, ties one, loses 23. AGI Eval gain -.68016 pp, BIG-bench +1.03897 pp, other -.09742 pp. This is a descriptive existence example with substantially lower training proxy and fewer parameters, but not a matched-budget or measured inference experiment. It is the only such winner in this selected subset and disappears if RefinedWeb is removed. Leave-one-corpus-out strict-cap mean differences range -4.02818 to -3.94164 pp, without refitting.

Compare the same 154M/8x vs 412M/1x pair across corpora: C4 +.61157 pp, RedPajama -.66142 pp, RefinedWeb +.91351 pp. Total proxy ratio 1.11513; nonembedding ratio 1.03408. Thus the approximate compute-matching decision depends on treatment of embeddings. Corpus heterogeneity and lack of per-example paired scores preclude confident population inference. No seed replication established.

## Exploratory sensitivity to task-family selection

The primary predeclared selection is empty; after observing this, additionally applied the same [.8,1.05] rule to nonembedding proxy only, explicitly post-hoc. Three eligible pairs per corpus. Select on all tasks outside fixed held family (4 AGI Eval, 15 BIG-bench, 27 other), independently per corpus. In all nine selections the same nominal 154M/8x vs 412M/1x pair was chosen. Held-out gains (pp):

| Corpus | AGI Eval | BIG-bench | Other |
|---|---:|---:|---:|
| C4 | -1.95049 | +.86319 | +.85134 |
| RedPajama | +.39957 | -.84327 | -.71757 |
| RefinedWeb | -.11542 | +1.40064 | +.79532 |

5/9 positive; not nine independent tests. The favorable C4 and RefinedWeb mean-score gains conceal losses on AGI Eval, and RedPajama development gains are all negative even though we selected the best candidate. A candidate should not be deployed simply because it is best among inferior choices. Pair-level mutation audit overwrote every held-family difference with 42 (sentinel, not actual score) and corresponding family average: all nine selected identities and development scores unchanged. This tests the selection function only, not upstream evaluation leakage or raw-data ingestion. Because the benchmark data were already inspected, even the held-family design is retrospective, not independent confirmation.

## Mathematical companion and next gate

See memory-kernel.md for exact hidden-state elimination, intervention-only recovery via formal power series inversion, finite noisy-response uncertainty and a Hankel-rank lower bound on additional recurrent memory. This provides a falsifiable distinction between a fixed-driver uncoupled null and delayed cross-capability interaction, given selective full-rank interventions and reset. The result is classical realization mathematics applied to our hypothesis, not a claimed new general theorem. It does not establish nonlinear mixed interactions, which require further controlled factorial tests. No new LLM dynamical forecasts, equilibrium Jacobians or bifurcations were tested in this milestone; previous results remain unchanged.

The architecture comparison supports only conditional smaller-model performance on particular corpora/benchmarks. A predeclared matched evaluation/inference budget experiment requires actual token-by-token FLOPs or hardware cost, identical prompts and decoding, several independent training seeds, intervention-preserving compression versus ordinary compression and sham controls. Neither parameter count nor estimated training FLOPs establishes actual deployment cost.

## Verification and limitations

All 288 pair records and individual 46-task score differences in results.json; metadata archives retain source paths and Git blob hashes. Core run and plot functions executed from refetched committed source and data; regenerated results.json and summary.svg byte-identically (see audit.json). Primary outputs unchanged when exploratory sensitivity was added. The standalone Node filesystem wrapper and SVG visual rendering were not separately tested. Figure plots all 285 pairs within 1.15 total-compute cap and explicitly labels the alternate-proxy sensitivity. No paid compute, no new model training. The source files were retrieved via GitHub connector. No new independent task-level checkpoint trajectories or measured inference costs obtained; do not tune further on this reused endpoint panel.
