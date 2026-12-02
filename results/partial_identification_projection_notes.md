# Partial-identification forecast projection: executed 2026-12-02

Protocol 9c25dbe8e90f9b0f86444dd157e0f45356a28d32; implementation 326e03550f4ef418695e151bbb3a5c43724b0734. Local script Git blob 7582110734be7c6ae67659206fc27f490b0c57a1 matches fetched committed blob. Script SHA256 193129ac876ed3e4615cc6308109a21d238ae5da0b54d0a81b6b4351a57df3bf. Two actual executions, Python NumPy 2.3.5/SciPy 1.17.0, single BLAS thread, byte-identical JSON SHA256 fe8602e05fb646ac8042cd069d2a7b0bb93a4013338514951bc14cc273f169fc. Reproduce:
```
OPENBLAS_NUM_THREADS=1 python scripts/partial_identification_projection.py > projection.json
# optional archive assertion:
OPENBLAS_NUM_THREADS=1 python scripts/partial_identification_projection.py results/llama_format_trajectory.json > projection.json
```
The two local executions used embedded counts transcribed from the fetched pinned archive, not optional raw-file verification. All 26 counts/bounds were available in connector response. No new raw grading. 300 LP solves; exact quadratic endpoints independently reconstructed via coefficient-polytope vertex enumeration, max absolute difference 1.6653345369377348e-15. Maximum equality discrepancy of endpoint KL 2.220446049250313e-16. No paid compute.

## Theory
Given feasible projected interval [L,U], KL(p||q) is convex in p and the maximum is attained at endpoints. For q in (0,1), KL(L||q)-KL(U||q)=H(U)-H(L)+(U-L)logit(q). Thus the minimax oracle-regret centre is logistic((H(L)-H(U))/(U-L)); for L=U use L, with numerical clipping. This lies in [L,U] by the secant slope of entropy. The maximum of two endpoint regrets is minimized where they cross (one decreases, the other increases over [L,U]). The linear constraints on historical and future probabilities are exact for the specified discrete third-difference assumption, not an identified smoothness bound. The future projection is convex, so each point in it is feasible in the continuous relaxation. Fractional counts are on a finite lattice in reality; the LP is an outer bound if one enforces that lattice.

## Forecast results
Mean projected interval width, pooled by horizon, proportion units:
| delta | 25-step (16) | 50-step (14) |
|---|---:|---:|
| 0 | .61434375 | .75407143 |
| .005 | .62875000 | .78792857 |
| .02 | .66480208 | .86378571 |
| .1 | .79414583 | 1 |
| unrestricted | 1 | 1 |

Exact quadratic widths by arm: inverted .25078125/.50814286; wronglabel .97790625/1. Every projection contains its future identification interval, not evidence of accurate probabilistic calibration. Projection centres perform poorly relative to history averages under worst-case oracle KL evaluated on actual future identification sets. Strict score log loss is a different estimand.
| Model | Strict LL 25/50 | Worst-case oracle KL 25/50 | Latent LL bounds 25 | Latent LL bounds 50 |
|---|---|---|---|---|
| strict persistence | .540135/.544526 | .163532/.167378 | [.540135,.833823] | [.544526,.836779] |
| midpoint persistence | .578954/.580906 | .043554/.042481 | [.578954,.703255] | [.580906,.702116] |
| midpoint mean5 | .579931/.581396 | .041891/.038794 | [.579931,.701619] | [.581396,.700933] |
| mean-bounds KL centre | .576688/.578176 | .041358/.038740 | [.576688,.704835] | [.578176,.704273] |
| exact quadratic centre | .638558/.651720 | .102286/.111265 | [.638558,.677613] | [.651720,.675126] |
| delta .02 centre | .648067/.651047 | .112800/.110035 | [.648067,.677266] | [.651047,.674093] |

Exact quadratic improvement vs midpoint mean5: [-.061628,.027006] / [-.074276,.029759]. Mean-bounds centre improvement [-.003217,.003243] / [-.003340,.003221]. All paired gain intervals include zero. Calibration bias bounds for midpoint mean5 [-.098463,.106662] / [-.097357,.104214], exact quadratic [-.045774,.159351] / [-.036962,.164609]. Sharp marginal continuous-box bounds at each fixed horizon, not population confidence intervals. Calibration bias of strict persistence entirely nonpositive in both horizons. No actual latent labels are available. Different risk objectives can rank methods differently: worst-case LL favors hedging toward .5 whereas worst-case oracle regret subtracts entropy of the latent outcome. Neither proves superiority under actual unknown correctness.

Exploratory threshold diagnostic added after execution (not a frozen emergence test): at 50% proficiency, exact quadratic projection straddles threshold in 9/16 and 13/14 origins; remaining 7 and 1 exclude proficiency, none certify it. At delta .02, 10/16 and 14/14 straddle. Historical weak-state eligibility not tested. There is no verified transition.

## Acquisition investigation
Inspected CMU-AIRe/MRT Git tree f525c7998e0a5be293720623fa5c0b2fe7ceb033 recursively, not truncated. Evaluation code and training reproduction report available; report contains base and 248-step per-benchmark outcomes, not repeated matched checkpoints. No raw scored evaluation time series identified in inspected tree. https://github.com/CMU-AIRe/MRT/blob/main/train/rl/REPRODUCTION.md
Compute-multipliers release spans seven architecture recipes and seven corpora, but published design is separately trained compute-budget endpoints and easy multiple-choice tasks; run.json has loss history, not established longitudinal capability history. Current published inventory differs across card revisions; pin before acquisition. https://huggingface.co/j23h67/compute-multipliers-checkpoints
MLFoundations scaling release provides 104 terminal models (11M–6.9B) and 46 downstream tasks, with training loss logs for some runs. Could test cross-sectional scale generalization, not temporal derivatives without repeated checkpoint evaluation. https://github.com/mlfoundations/scaling

Limitations: retrospective already-seen outcomes, only two reward arms at one size; five regularly spaced coordinates; smoothness grid uncalibrated; publisher boxed scores treated as valid; no independent regrade, no loss/compute or prerequisite feature comparison, no new family, no population confidence intervals. Data acquisition remains the priority rather than further optimizing this cohort.
