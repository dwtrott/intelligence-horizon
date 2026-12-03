# Support-aware cross-family transfer: executed 2026-12-01

Protocol frozen at 30692f29971b862e4144bf4f408ed2b68eef5e40 before executing this exploratory reanalysis of previously inspected outcomes. Script blob 9962621968b47e1221f37dd0c3d31216ab991c3f matches local executed file. Two single-thread local runs were byte identical, output SHA256 ee102094277e652666cb33d1528842f1490e32fcc15a6f47667392c36ca93583. Run from repository root with pinned archives: OPENBLAS_NUM_THREADS=1 python scripts/support_aware_transfer.py olmo_common_support.json zgcm_backtest.json support_aware_transfer.json. Output includes all forecasts, calibration bins, macro/micro metrics, nonoverlap and temporal-block sensitivity, origin IDs and leverage diagnostics.

Matched train/test counts: Olmo 29/232, ZGCM 31/30 (raw full 31/236 and 33/30). Olmo weighting equal by size. Matched macro log loss:

| Method | Olmo->ZGCM | ZGCM->Olmo |
|---|---:|---:|
| Persistence | .543081658 | .497878859 |
| Target-only | .540557161 | .502132122 |
| Raw history | .540310591 | .866502369 |
| Raw static | .565238147 | .780490661 |
| Raw velocity | .578084324 | .703834913 |
| Raw curvature | .590793258 | .704793358 |
| Ordinal history | .543804757 | .503637061 |
| Ordinal static | .542764683 | .503364932 |
| Ordinal velocity | .542466929 | .503454829 |
| Ordinal curvature | .542417453 | .503472769 |
| Ordinal velocity soft | .542271027 | .500360753 |

Ordinal static outside max source training leverage: 86.67% and 43.53%, versus 100% both raw. Ordinal history->static improvements .001040075 [ .000381171,.001576575 ] and .000272128 [-.000600811,.001224532]. Static->velocity .000297754 [-.000075361,.000780553] and -.000089896 [-.000417283,.000301906]; velocity->curvature .000049476 [-.000111966,.000244978] and -.000017940 [-.000471634,.000439705]. Ranges descriptive three-horizon blocks, not confidence intervals. Ordinal soft velocity relative to persistence improvement .000810630 [-.000954553,.002287979] and -.002481894 [-.003148584,-.001760768]. Bias for ordinal static -3.3404 pp and -0.0886 pp; squared error .00214211 and .00187992 versus persistence .00210775 and .00010121.

Full raw static soft gate .543055221 and .497645403 versus persistence .543081658 and .497638579; hard gate always falls back to persistence. Safety gate removes nearly all raw model deviations but does not reliably improve forecasting. Ordinal representation substantially reduces large cross-family errors, but simple target-only/raw history wins on ZGCM and persistence wins on Olmo. No robust derivative benefit. Rank windows are over available eligible origins, not the full checkpoint history; rank resolution varies with sampling cadence, rank normalization loses magnitude, and relative compute changes together with ranking (not separately identified). Target labels still nominally comparable only. Leverage threshold is not a formal distribution-support guarantee. Existing outcomes reused, no novel emergence event, no population inference. Local reproducibility verified; CI remains to be checked.

# Additional math data candidate inventory

DeepScaleR: https://github.com/PraMamba/DeepScaleR (archived fork of project), publisher-linked https://wandb.ai/mluo/deepscaler-1.5b ; reported 8k migration compresses 1600 steps to 400-500 and context changes at steps 1040 and 1520. DAPO: https://github.com/BytedTsinghua-SIA/DAPO ; https://wandb.ai/verl-org/DAPO%20Reproduction%20on%20verl ; release links identify early and full records. Web access redirected to inaccessible Forge pages, not proof data are absent. Probe anonymous GraphQL for key names only and preserve failure status; no scores examined. Before fitting, require aligned independent benchmark/precursor measurements and true step/compute reconstruction across context changes, not training reward treated as math proficiency. Shared Qwen lineage is not independent architecture. ORZ source README confirms plotted benchmark curves but no machine-readable history verified. No paid compute authorized.
