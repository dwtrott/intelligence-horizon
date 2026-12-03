# Ada shape replication, executed 2026-12-01

Frozen protocol 545908603c75cc55ee80a51d215bd8c6a0eaf9f7; implementation de75cc30fe2e3d117823d7369584ba9075b48e99. Git blob 85ba60e9118f77e32f417fd3b208e5e6a95425d5 exactly equals local executed script. Two executions byte-identical SHA256 fd11bda9ed62860ca28710781677834ad67b2694ed422b134d2911cec4af5dae. Reproduce from raw artifact 15465143457 and inventory 15465757430:
```
python scripts/ada_shape_transfer.py ada-raw.zip ada-coordinates.zip ada_shape_transfer.json
```
Both source CSV hashes matched inventory. 100 matched k=1,2 coordinates each for Minerva (272 items) and OlympiadBench (675 items), all moments feasible. 84 exact duplicate OlympiadBench rows collapsed across k=1,2, no conflicting duplicates. Reduced original split exactly retained (12 train/16 test, 3/2 related runs, 100-step horizon). Prior k=1 residual baseline metrics reproduced.

| Model | Log loss | Aggregate squared error | Bias |
|---|---:|---:|---:|
| Step only | .649103550 | .000433798 | -.000712457 |
| Minerva static | .649146569 | .000455152 | +.002565976 |
| History | .649166392 | .000464610 | +.002910691 |
| Minerva velocity | .649220634 | .000490175 | +.002927422 |
| Persistence | .649280365 | .000516308 | -.001015625 |
| Precursor shape velocity | .649290132 | .000523628 | +.006208608 |
| Precursor shape curvature | .649316262 | .000536060 | +.006766156 |
| Joint shape velocity | .649342745 | .000548576 | +.008015600 |
| Target shape velocity | .649392833 | .000572407 | +.008310471 |

Minerva shape velocity improves upon its static counterpart by .000059882, both runs positive; nonoverlap +.000003163, three-horizon range [+0.000000096,+.000079707]. Does not beat persistence or step-only; step-only advantage .000186582 macro, nonoverlap comparison reverses (+.000012735 favoring shape). Target shape velocity harms vs static by .000048388; joint velocity improvement .000008288 reverses under nonoverlap (-.000021736). All three shape curvature additions worsen macro and nonoverlap scores. No general validation CE or physical compute available. Block ranges descriptive, no inferential CIs. With 12 training forecasts and highly related runs, do not claim independent-family transfer; k=1 outcomes previously inspected. No new sustained emergence events.

## Actual item-level schema verification

CI run 46732166971 job 142946203713 succeeded; artifact 15534236686 downloaded, ZIP SHA256 matches GitHub digest 4499aafb1951f63ad956f797fb568f5184b5be27cb636c9a08c703e60cbb18a7. Pinned raw dataset revision 60221d1033262a41896415e41fff07b5205490c5, grpo_n8/minerva_math/global_step_250. Both HTTP 206 prefixes 2 MiB, each 15 complete rows, all with problem, gt, prompt, 64 response strings; scored file additionally 64 float scores. Total size scored 35,937,901 bytes, unscored 35,847,597. Scored prefix SHA256 d12c9c98a7a1cfbf0f8c8e31ea9ce3e015d6f2269f58430e29ba112ae1612eb9; unscored 3269129bfb301e0d4bc3dc97d3d0ee5e9f8f08a0f1a1a2749e4470765068efd8. Schema alone does not establish binary scoring, matched identities, estimator equivalence or response independence. Local DNS still unavailable, so bounded public CI full-file early checkpoint audit is needed. No paid compute used locally.
