# Original RetinexNet sources (unchanged)
Source: https://github.com/weichen582/RetinexNet/tree/fdc15ebc179209d17c77371a825df351a5be3ff5

- main.py: author training/test entry point
- model.py: author model definitions and training routines
- utils.py: author image and augmentation helper functions

These files are preserved byte-for-byte for comparison, not used as the project 3C launcher. See [3C model.py](../RetinexNet-3C/model.py) and [workflow.py](../RetinexNet-3C/workflow.py). The original MIT license is retained.

The original model.py is the canonical verified model source for the RetinexNet 4.1 Colab training and testing panel.

## Standalone training and evaluation

The original RetinexNet architecture, loss definitions, optimizer, single-channel illumination and three original author files are unchanged. This is a local packaging-only change for the same scientific comparison protocol used in Colab 4.1. Copy this folder alone; no sibling model source is required.

| File | Source / packaging change |
|---|---|
| `model.py`, `main.py`, `utils.py` | [Original RetinexNet, fixed revision](https://github.com/weichen582/RetinexNet/tree/fdc15ebc179209d17c77371a825df351a5be3ff5); byte-for-byte unchanged, MIT licence retained. |
| `protocol_workflow.py` | [Verified project workflow](https://github.com/human-centered-computing/tapetum-framework/blob/45cf011c3b3f0542cee3b44e76e22eb3638c8e7a/Retinex-Tapetum-2026/source/Retinex-3C/workflow.py), SHA-256 `d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890`. Exact copy; the standalone entrypoints use only channel count 1, the verified local author model and common training/data/noise helpers. The historical download function is never called by them. |
| `evaluate.py` | [Common evaluator](https://github.com/human-centered-computing/tapetum-framework/blob/c7cdef4a1ab0e470a675980b31d868dcb7a24aa6/Retinex-Tapetum-2026/source/Model-Evaluation/evaluate.py), SHA-256 `9b96a4c00db7519d968179529e7427c34b3f90a9d250e0ddd5920d54b628c023`. Exact metric implementation, bundled locally. |
| `standalone_train.py` | `train_one` / `main`: explicit destination and dataset arguments, one-channel training, local source SHA verification, same loop, LR schedule, seed, optimizer and protocol identity. |
| `standalone_test.py` | `run` / `main`: independent test, local sources and compatible checkpoint proof, identical common metrics and output conventions. `local_checkpoint` resolves a copied checkpoint's local basename without editing its metadata. |
| `requirements*.txt`, `test_standalone.py` | Portable environment and offline reproducibility controls. |

Use Python 3.10 or 3.11 in a virtual environment. Install the core dependencies:

```bash
python -m pip install -r requirements.txt
# Optional LPIPS / NIQE / BRISQUE / PI backends:
python -m pip install -r requirements-metrics.txt
```

Data directories for training must be `Train/Low`, `Train/Normal`, `Test/Low`, `Test/Normal`, with corresponding filenames. From this folder:

```bash
python standalone_train.py --dataset /path/to/dataset --model-root ./models/RetinexNet/checkpoints
python standalone_test.py --dataset /path/to/dataset --weights ./models/RetinexNet/checkpoints --output ./results/RetinexNet --paired --metrics psnr ssim lpips niqe brisque pi loe reflectance-noise illumination-noise relit-noise enhanced-noise performance visual
```

Defaults: DecomNet 100 epochs then RelightNet 100 epochs, batch 16, crop 96, seed 42, learning rate 0.001 then 0.0001 from epoch 21 of each stage. `--resume` requires an exactly matching saved training protocol; a fresh run refuses an existing output directory. Supply the completed checkpoint directory containing `complete.json`, `Decom/` and `Relight/` to independently test weights from the same verified Colab 4.1 protocol; no retraining required. Unpaired test: omit `--paired` and choose blind metrics. The output directory must be new. Only standard packages and optional metric model weights may require installation/download; source code is local. Results and metric conventions remain unchanged.

Validation: `python -m unittest -v test_standalone`; the real tiny TensorFlow train/test smoke test runs only when TensorFlow and legacy Keras are installed.

<!-- TRAINING-LOSS-STANDARD -->
## Training losses and optimization

The first seven terms train DecomNet; the last two train RelightNet. Original single-channel illumination is retained. Adam uses the configured LR (default 0.001) for the first 20 epochs of each stage, then one tenth. No GAN/discriminator.

| Loss / function | Weight | Purpose | Source |
|---|---:|---|---|
| recon_loss_low | 1.0 | Reconstructs the low-light image as R × L. | [`model.py`:76](model.py#L76) |
| recon_loss_high | 1.0 | Reconstructs the normal-light image. | [`model.py`:77](model.py#L77) |
| recon_loss_mutal_low | 0.001 | Cross-reconstructs low light with normal reflectance. | [`model.py`:78](model.py#L78) |
| recon_loss_mutal_high | 0.001 | Cross-reconstructs normal light with low reflectance. | [`model.py`:79](model.py#L79) |
| equal_R_loss | 0.01 | Encourages matching reflectance of the same scene. | [`model.py`:80](model.py#L80) |
| Ismooth_loss_low | 0.1 | Edge-aware low-light illumination smoothness. | [`model.py`:83](model.py#L83) |
| Ismooth_loss_high | 0.1 | Edge-aware normal-light illumination smoothness. | [`model.py`:84](model.py#L84) |
| relight_loss | 1.0 | Matches enhanced RGB to the normal-light target. | [`model.py`:81](model.py#L81) |
| Ismooth_loss_delta | 3.0 | Edge-aware regularization of relit illumination. | [`model.py`:85](model.py#L85) |

Total losses: [`model.py`:87](model.py#L87).
