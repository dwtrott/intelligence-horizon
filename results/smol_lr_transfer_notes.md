# Smol learning-rate transfer: negative persistence-anchored result (2026-12-02)

Frozen design: research/smol_lr_transfer_frozen.md, commit cfc8fc4690c4243f748e55e1e3355027ed3d68f6. Implementation 9b23b90dcce448a7dba8057324a9f6b9178b748e. Public CPU workflow 46827349511, job 143275581152 completed successfully. Two executions with matching SHA256 for both fit and prediction JSON; artifact 15577458852 (https://github.com/dwtrott/intelligence-horizon/actions/runs/46827349511/artifacts/15577458852), ZIP SHA256 a71a93da0ad9f9f880f73820dd8bf6d77b71ad49ddc6ef6a15a6e3bfc80dfc96. Artifact downloaded and verified locally. Independent scipy BFGS refit and NumPy metric replay: maximum absolute prediction discrepancy from archived coefficients 1.6653345369377348e-16, from independent refit 2.964445295905449e-7, maximum archived gradient 9.994048770522491e-10. All pooled/run/disjoint metrics and paired contrasts independently reconstructed; two local verification outputs identical. This local replay uses archived features, not the raw upstream CSVs.

25 training origins from five nonbaseline attention runs, 13 held-out origins from three nonbaseline LR runs. No pooling of the possibly shared baseline. Origins 17–20 for LR 1e-4 and LR 5e-3, 17–21 for LR 5e-2. 20 of 33 candidate origins excluded by frozen complete-case gate. Three strictly disjoint windows. Every test row has at least one feature outside training marginal support (all have log-token exposure outside support, by design).

| Model | pooled log loss | MSE | ECE |
|---|---:|---:|---:|
| Persistence | .645212623 | .000160714 | .007815974 |
| Constant logit drift | .645418136 | .000234766 | .011921794 |
| Direct history | .645604943 | .000325995 | .010571917 |
| Target linear extrapolation | .645733950 | .000366937 | .004379451 |
| Direct acceleration | .646154458 | .000555125 | .016016804 |
| Anchored acceleration | .652826094 | .003502682 | .044275648 |
| Anchored history | .653087483 | .003622199 | .044567241 |
| Anchored velocity | .653367893 | .003751137 | .045197428 |
| Anchored static | .653784651 | .003943765 | .046286245 |
| Anchored loss+tokens | .671962033 | .012697149 | .051994379 |

Positive paired delta means added predictor helps. Anchored static minus velocity pooled .000416758, disjoint .000355725, per-run (1e-4,5e-3,5e-2) [.000003089,.000020935,.001064352]. Velocity minus acceleration pooled .000541799, disjoint .000354276, per-run [-.000022580,-.000051115,.001467634]. Exact 27 equal-run bootstrap draws give descriptive ranges [0.000003089,0.001064352] and [-.000051115,.001467634]. Three correlated/same-family configurations cannot establish population confidence. Anchored history minus acceleration pooled .000261390 but negative in two runs. Persistence minus anchored acceleration pooled -.007613471, disjoint -.005898065, descriptive range [-.019456362,.000066721]; per-run [.000066721,-.000490047,-.019456362]. Anchoring worsens versus direct full derivative model by .006671635 pooled. Persistence remains best pooled. Target linear has lowest pooled ECE. Constant drift is best in 3 disjoint observations, insufficient for ranking inference. Anchored full model overpredicts by .026827037, persistence underpredicts by .006869142. The extreme learning-rate run dominates the apparent derivative gain and large error. The frozen success gate fails.

Do not interpret marginally positive nested velocity gain as practical forecast superiority. Offset formulation alone does not ensure safe extrapolation: it still learns a correction that can become large outside support. Next fresh-data gate: compare persistence, drift and support-aware residual shrinkage on a new panel, not optimize on these inspected LR outcomes. Require physically comparable loss/compute and mathematical checkpoint histories at multiple scales. OpenMathInstruct-2 (https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) reports Llama3.1 8B and 70B math endpoints, but repeated scored checkpoints have not been established. Do not derive a time series from endpoints. ARC remains generic proxy; token exposure is not measured FLOPs, publisher loss type not verified, no item counts for noise deconvolution. Five-point smoothing only. No genuine emergence event claim or paid compute. Existing PR-triggered workflows also ran on new commits.
