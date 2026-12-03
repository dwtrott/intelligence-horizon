# ZGCM rolling selection results (exploratory)
Protocol commit 318cc1ee86b56688e930761c33415b0f42960c41; implementation daecdf9452d4b231e623f852df5f174b517f62d7, blob 5e8f4e008fa8dc013bbea6275f01b5eafc66efa7 matches local git hash-object. Two local executions with numpy 2.3.5 yielded byte-identical JSON, SHA256 dd5a60ea6c559b2ba5466d47f036f9398563d2756b899587eaf7078f72feb8c4. All 15 original fixed prediction vectors match CI artifact within 1e-12. No independent CI execution of this new selection audit yet.

Reproduce: download artifact 15480844267 from run 46636082969; unzip; python scripts/zgcm_rolling_selection.py zgcm_backtest.json zgcm_rolling_selection.json. Input JSON SHA256 94e75f6863e5b45a72398b1b15cd2cf43461d21a81ad07171a3a7fd49f67797c.

15 purged inner validation origins (503784 through 671784 inclusive, spacing 12000), training counts 12 through 26. The baseline, static-eligible and velocity-eligible candidate pools all select residual_history (inner loss .5510096793266824); curvature-eligible pool selects level_curvature (.5508967126337896). No outer outcomes used in selection. Held-out results:

| Candidate pool | Selected | log loss | aggregate squared error | bias |
|---|---|---:|---:|---:|
| baseline | residual_history | .5398188597354466 | .0010299067587593777 | .0015755358695528465 |
| +static | residual_history | .5398188597354466 | .0010299067587593777 | .0015755358695528465 |
| +velocity | residual_history | .5398188597354466 | .0010299067587593777 | .0015755358695528465 |
| +curvature | level_curvature | .5438397767769473 | .0023029287899055863 | .03213818818469946 |
| persistence | persistence | .5430816576508446 | .0021077473958333332 | .0036458333333333334 |

Curvature addition improvement -0.004020917041500556; nonoverlap -0.0029717754418074377 (15 origins); three-horizon block range [-0.011301698154257559,0.0024564604222594433]. Static/velocity zero improvement because same model selected, not proof of zero population effect. Slight inner curvature advantage reverses on outer holdout. The alias residual_static in the audit output points to selected static-pool model, not necessarily a static-feature model. All comparisons conditional on one training trajectory; procedure designed after frozen original outcomes were viewed, so exploratory. No paid compute.

Next: preserve these negative results; for independent coefficient-transfer validation first establish matching benchmark units, shots, task definitions, horizons, and compute coordinates. For free-response mathematical emergence acquire a dense independent checkpoint panel with confirmed positive and negative events before fitting. Do not adjust event thresholds post hoc.
