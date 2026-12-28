# RetinexNet-Refinement

Güncel model adı: `RetinexNet-Refinement`. Refinement içeren model. Eğitim / test: `standard_panel.py`; normal eğitim devam eder, reset tarihli yedekle baştan başlar. Aşağıdaki eski deney notları tarihsel bağlamdır.

# RetinexNet-Refinement

Freeze the completed, original single-channel RetinexNet DecomNet and RelightNet checkpoint. Train only the exact same Wiener-guided bounded residual branch as RetinexNet-3C-Refinement using the same input slots, loss, Train/validation split and metrics. The verified historical workflow is adapted only to validate channels=1 and instantiate the original author graph. Its repeated illumination view serves the identical 18-channel auxiliary input architecture; native illumination/relight outputs are saved as single-channel images and arrays.

Canonical weights: `models/RetinexNet-Refinement/<dataset>/checkpoints`; results: `results/RetinexNet-Refinement/<dataset>`. Test mode uses an isolated run below tests. The original RetinexNet checkpoint is read only. No training or evaluation starts when the Colab panel opens. Actual trained checkpoints and GPU execution must be validated in Colab.

<!-- TRAINING-LOSS-STANDARD -->
## Training losses and correction

The baseline DecomNet/RelightNet are frozen. Adam (default LR 0.001) trains only the Wiener-guided RGB residual network. Final output is base plus a bounded ±0.08 learned residual, clipped to [0,1]. Wiener filtering is not a trainable network or a loss. No GAN/discriminator.

| Loss / function | Weight | Purpose | Source |
|---|---:|---|---|
| charbonnier_loss | 1.0 | Robust L1-like pixel error. | [`losses.py`:29](../RetinexNet-3C-Refinement-Tapetum/Common/Reference/losses.py#L29) |
| ssim_loss | 0.35 | Structural similarity loss, 1 − SSIM. | [`losses.py`:46](../RetinexNet-3C-Refinement-Tapetum/Common/Reference/losses.py#L46) |

Objective: [`wiener_workflow.py`:17](../RetinexNet-3C-Refinement/wiener_workflow.py#L17).

## Portable stand-alone CLI (new, existing Colab entry points unchanged)

Copy only this entire model folder, its dataset, and optionally the compatible frozen checkpoint directory. No sibling project source or runtime external model-code download is required. Install the normal packages listed in `requirements.txt` (optional LPIPS/NIQE/BRISQUE/PI require their external metric model weights already cached for offline tests). Keep `_portable/` files intact. Source verification and training create a temporary compatibility layout from local SHA256-verified files, never edit the copied source or original checkpoint.

```bash
python standalone.py verify-source
# Optional: if compatible frozen checkpoint weights do not already exist:
python standalone.py train-base --dataset /data/paired --output /work/base
# Frozen weights are the completed baseline arm /work/base/RetinexNet-1C.
python standalone.py train --dataset /data/paired --frozen /work/base/RetinexNet-1C --output /work/refinement
python standalone.py test --dataset /data/paired --frozen /work/base/RetinexNet-1C --weights /work/refinement --output /work/result --paired --metrics psnr ssim loe visual
# Reference-free test: omit --paired, choose reference-free metrics.
```

The refinement **trains only the residual network**; the explicit train-base command is optional, not automatic. It creates compatible native checkpoint weights using the bundled baseline graph; existing weights can be supplied instead. Baseline training defaults 100+100 epochs, batch 16, crop 96, author's first-20-epochs learning-rate schedule. Refinement defaults 100 epochs, batch 16, crop 96, constant Adam LR .001, Low + Wiener structure, Charbonnier 1.0 and SSIM .35. Test checks the original checkpoint protocol, all weights' SHA256 and original workflow/guide SHA. Only absolute frozen checkpoint prefixes may differ **for testing** if the underlying files and protocol remain identical. Resuming a relocated legacy refinement checkpoint is not silently supported; original path/protocol must match or start a fresh run. This avoids changing historical training semantics. No machine-specific GPU training has been verified; CPU residual forward passed locally.

Source provenance: `_portable/manifest.json` lists every copied file and exact SHA256. Baseline workflow and native upstream model are the project [45cf011 source snapshot](https://github.com/human-centered-computing/tapetum-framework/tree/45cf011c3b3f0542cee3b44e76e22eb3638c8e7a/Retinex-Tapetum-2026/source), native RetinexNet author commit [fdc15eb](https://github.com/weichen582/RetinexNet/tree/fdc15ebc179209d17c77371a825df351a5be3ff5) (MIT notice included), identical shared loss/config from that source snapshot, and the common evaluator from [c7cdef4](https://github.com/human-centered-computing/tapetum-framework/tree/c7cdef4a1ab0e470a675980b31d868dcb7a24aa6/Retinex-Tapetum-2026/source/Model-Evaluation). The canonical Wiener workflow and residual source are unchanged bytes from this project's current model folder; 1C deterministically applies the same strict adaptation as its existing Colab wrapper.

### Reproducible acceptance smoke

On 27 December 2026, this standalone model passed real isolated CPU baseline training (1 epoch per stage), residual training (1 epoch), paired and unpaired tests on a tiny synthetic dataset, including correct reference-metric gating and relocated frozen-checkpoint hash verification. Reproduce with `python smoke_standalone.py` after installing requirements. Tested TensorFlow 2.16.2, tf-keras 2.16, PyTorch 2.2.2, NumPy 1.26.4; no project data, GPU-quality result, optional downloaded metric weights, or external model source was tested.
