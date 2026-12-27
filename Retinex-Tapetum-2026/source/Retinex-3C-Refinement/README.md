# Retinex-3C-Refinement

Frozen full RetinexNet-3C enhancement + independent residual refinement, optionally Wiener-guided structural information. RetinexNet did not include the newly added refinement network.

- wiener_residual.py and wiener_workflow.py: byte-identical sources used in 5.2.2; existing checkpoint source/guide hashes are preserved.
- wiener_residual_annotated.py: equivalent addition with START/END author markers.
- test_wiener_residual.py and test_wiener_workflow.py: tests for the same implementation.
The original execution layout expects Tests/6-RetinexNet-Full/workflow.py, Tests/5-RetinexNet-3C-Detail/wiener_workflow.py and shared losses.py/config.py. The fixed Colab loader maps these canonical GitHub folders into those runtime paths, ensuring previous source hashes and checkpoints remain compatible. No new result is implied.

## Reference and change map
The fixed baseline is [RetinexNet-3C full training workflow](../Retinex-3C/workflow.py), ultimately derived from [the pinned author model](https://github.com/weichen582/RetinexNet/blob/fdc15ebc179209d17c77371a825df351a5be3ff5/model.py). The actual previous sources were the [Wiener experiment at 046ef6b](https://github.com/human-centered-computing/tapetum-framework/tree/046ef6b1d94f39b7ea3537f1614b78d5afb9d3d8/Retinex-Tapetum-2026/source/Tests/5-RetinexNet-3C-Detail). The historical bytes are kept:
- wiener_workflow.py — 218cb52bc2105d1bd88059689414f2f34ae48207f2f2e01d7f657a72e66014a9
- wiener_residual.py — 9365cbd6fe72919b06a8a0b4b1922452742fc6257ee84dbd44423c8448d9090d

| File / original code location | Addition / reason |
|---|---|
| wiener_residual.py 7–9 | Optional input slots, three modes, RGB luminance weights. |
| 17–37 | Flat-region proxy and per-channel Wiener filtering; estimate local noise-like variance without claiming ground-truth noise. |
| 38–51 | Signed luminance HF from R×L or cleaned R×L; choose no-HF/raw-HF/Wiener-HF. |
| 53–65 | Added residual network, three-channel ΔI bounded by 0.08 tanh; clamp base+ΔI to [0,1]. Original RetinexNet lacks this network. |
| wiener_workflow.py 13–20; 40–67 | Charbonnier/SSIM objective; verify and freeze trained original 3C baseline. |
| 73–101 | Select auxiliary channels, zeros for disabled inputs; retain equal architecture, track source/checkpoint/protocol hashes. 22 channels total for selectable version: 18 auxiliary, 3 base, 1 structure. Low+structure has 7 effective channels. |
| 102–147 | Train residual only, using Train and separate validation, Normal target; no Test training. |
| 153–254 | Held-out metrics, image recording and comparison against matching baseline. |

The annotated references (`wiener_residual_annotated.py` and `wiener_workflow_annotated.py`) have START/END, Title, Description and are AST-equivalent to the prior source. As the entire residual network is an addition to RetinexNet, no nonexistent old residual code is fabricated. The exact older implementation remains executable for previous checkpoints. The new Colab loader downloads these source names from the fixed GitHub revision and verifies historical SHA values. No fresh training or changes to baseline metrics are implied.
