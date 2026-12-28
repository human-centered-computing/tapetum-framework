# RetinexNet-3C

Güncel model adı: `RetinexNet-3C`. Refinement içeren model. Eğitim / test: `standard_panel.py`; normal eğitim devam eder, reset tarihli yedekle baştan başlar. Aşağıdaki eski deney notları tarihsel bağlamdır.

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

## Standard independent controls

`colab_ui.py` exposes separate Training and Test panels using the same interaction pattern as RetinexNet 4.1. The new `colab_runner.py` pins and materializes the exact historical executable, validates its frozen RetinexNet-3C checkpoint, trains the residual network only, and uses canonical paths `models/RetinexNet-3C-Refinement/<dataset>/checkpoints` and `Result/RetinexNet-3C-Refinement/<dataset>`. Cross-dataset tests use a separate `Cross-Dataset/<test>/trained-on-<train>` path. No experiment names are required. Checkpoint resume is protocol-checked; training and testing stage replacements until complete, with dated backups by default. Existing baseline and model sources are not modified. New shared project defaults are 100 epochs, batch 16 and crop 96; the historical run used 120 epochs/crop 48. Model-specific constant Adam LR .001, seed 42, selected Low + Wiener structural input, Charbonnier 1.0 and SSIM .35 remain. These are **not** the original RetinexNet hyperparameters, and the new training protocol will not silently resume a historical incompatible run.

The independent evaluator restores the trained residual and exact frozen checkpoint using provenance receipts, accepts paired and unpaired test images, disables PSNR/SSIM/LPIPS without a reference, and uses the same pinned RGB 8-bit metric engine as 4.1. `per_image.csv`, `summary.csv`, `protocol.json` (input, reference and enhanced file SHA256, weights, metrics, timing), `Hyperparameters.json` and `complete.json` are produced for matching evaluation. Timing includes full frozen RetinexNet and residual processing, after a warmup, synchronized with CUDA if present; it excludes image file operations. Reports distinguish new tests from original historical outcomes. Not all native Colab/GPU dependencies or actual trained checkpoints were available in the local isolated test; syntax, path and reference gating, and backup promotion tests are synthetic only.

<!-- TRAINING-LOSS-STANDARD -->
## Training losses and correction

The baseline DecomNet/RelightNet are frozen. Adam (default LR 0.001) trains only the Wiener-guided RGB residual network. Final output is base plus a bounded ±0.08 learned residual, clipped to [0,1]. Wiener filtering is not a trainable network or a loss. No GAN/discriminator.

| Loss / function | Weight | Purpose | Source |
|---|---:|---|---|
| charbonnier_loss | 1.0 | Robust L1-like pixel error. | [`losses.py`:29](../RetinexNet-3C-Refinement-Tapetum/Common/Reference/losses.py#L29) |
| ssim_loss | 0.35 | Structural similarity loss, 1 − SSIM. | [`losses.py`:46](../RetinexNet-3C-Refinement-Tapetum/Common/Reference/losses.py#L46) |

Objective: [`wiener_workflow.py`:17](wiener_workflow.py#L17).

## Portable stand-alone CLI (new, existing Colab entry points unchanged)

Copy only this entire model folder, its dataset, and optionally the compatible frozen checkpoint directory. No sibling project source or runtime external model-code download is required. Install the normal packages listed in `requirements.txt` (optional LPIPS/NIQE/BRISQUE/PI require their external metric model weights already cached for offline tests). Keep `_portable/` files intact. Source verification and training create a temporary compatibility layout from local SHA256-verified files, never edit the copied source or original checkpoint.

```bash
python standalone.py verify-source
# Optional: if compatible frozen checkpoint weights do not already exist:
python standalone.py train-base --dataset /data/paired --output /work/base
# Frozen weights are the completed baseline arm /work/base/RetinexNet-3C.
python standalone.py train --dataset /data/paired --frozen /work/base/RetinexNet-3C --output /work/refinement
python standalone.py test --dataset /data/paired --frozen /work/base/RetinexNet-3C --weights /work/refinement --output /work/result --paired --metrics psnr ssim loe visual
# Reference-free test: omit --paired, choose reference-free metrics.
```

The refinement **trains only the residual network**; the explicit train-base command is optional, not automatic. It creates compatible native checkpoint weights using the bundled baseline graph; existing weights can be supplied instead. Baseline training defaults 100+100 epochs, batch 16, crop 96, author's first-20-epochs learning-rate schedule. Refinement defaults 100 epochs, batch 16, crop 96, constant Adam LR .001, Low + Wiener structure, Charbonnier 1.0 and SSIM .35. Test checks the original checkpoint protocol, all weights' SHA256 and original workflow/guide SHA. Only absolute frozen checkpoint prefixes may differ **for testing** if the underlying files and protocol remain identical. Resuming a relocated legacy refinement checkpoint is not silently supported; original path/protocol must match or start a fresh run. This avoids changing historical training semantics. No machine-specific GPU training has been verified; CPU residual forward passed locally.

Source provenance: `_portable/manifest.json` lists every copied file and exact SHA256. Baseline workflow and native upstream model are the project [45cf011 source snapshot](https://github.com/human-centered-computing/tapetum-framework/tree/45cf011c3b3f0542cee3b44e76e22eb3638c8e7a/Retinex-Tapetum-2026/source), native RetinexNet author commit [fdc15eb](https://github.com/weichen582/RetinexNet/tree/fdc15ebc179209d17c77371a825df351a5be3ff5) (MIT notice included), identical shared loss/config from that source snapshot, and the common evaluator from [c7cdef4](https://github.com/human-centered-computing/tapetum-framework/tree/c7cdef4a1ab0e470a675980b31d868dcb7a24aa6/Retinex-Tapetum-2026/source/Model-Evaluation). The canonical Wiener workflow and residual source are unchanged bytes from this project's current model folder; 1C deterministically applies the same strict adaptation as its existing Colab wrapper.

### Reproducible acceptance smoke

On 27 December 2026, this standalone model passed real isolated CPU baseline training (1 epoch per stage), residual training (1 epoch), paired and unpaired tests on a tiny synthetic dataset, including correct reference-metric gating and relocated frozen-checkpoint hash verification. Reproduce with `python smoke_standalone.py` after installing requirements. Tested TensorFlow 2.16.2, tf-keras 2.16, PyTorch 2.2.2, NumPy 1.26.4; no project data, GPU-quality result, optional downloaded metric weights, or external model source was tested.
