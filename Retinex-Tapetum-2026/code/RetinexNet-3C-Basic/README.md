# RetinexNet-3C-Basic

Güncel model adı: `RetinexNet-3C-Basic`. Refinement kapalı (Base-only). Eğitim / test: `standard_panel.py`; normal eğitim devam eder, reset tarihli yedekle baştan başlar. Aşağıdaki eski deney notları tarihsel bağlamdır.

# RetinexNet-3C

RetinexNet-3C is derived from [RetinexNet](https://github.com/weichen582/RetinexNet/tree/fdc15ebc179209d17c77371a825df351a5be3ff5), extending single-channel illumination to RGB. The original MIT license, RGB reflectance, loss weights, Adam and two-stage training remain unchanged.

## Changes relative to RetinexNet

All seven changes are marked START/END in [model.py](model.py), with the previous statements retained as comments.

| Block / function | Before | After | Reason |
|---|---|---|---|
| [DecomNet reconstruction projection](model.py#L23) | 4 channels | 6 channels | 3 reflectance + 3 illumination |
| [DecomNet illumination slice](model.py#L31) | 3:4 | 3:6 | Retain native RGB illumination |
| [RelightNet output convolution](model.py#L59) | 1 channel | 3 channels | Predict color-specific relighting |
| [lowlight_enhance init, low illumination](model.py#L81) | concatenate scalar x3 | I_low | Already RGB |
| [lowlight_enhance init, normal illumination](model.py#L87) | concatenate scalar x3 | I_high | Already RGB |
| [lowlight_enhance init, relit illumination](model.py#L93) | concatenate scalar x3 | I_delta | Already RGB |
| [gradient](model.py#L144) | conv2d single-channel kernel | tiled kernel + depthwise_conv2d | Original spatial gradient per RGB channel |

## Standalone operation

Only this directory, the dataset and a Python environment are required. The graph is imported directly from `model.py`; there is no external model source download. `utils.py` is the unchanged original RetinexNet utility file. `evaluate.py` is the project's pinned evaluator (c7cdef4a1ab0e470a675980b31d868dcb7a24aa6; SHA-256 9b96a4c00db7519d968179529e7427c34b3f90a9d250e0ddd5920d54b628c023). The only additional technical change to `model.py` is the TensorFlow compat.v1 import. `standalone_train.py` and `standalone_test.py` provide local entry points without changing architecture or training losses. The prior pinned Colab workflow and checkpoints are retained.

Dataset: matching `Train/Low`, `Train/Normal`, `Test/Low`, `Test/Normal` directories. Defaults: 100+100 epochs, batch 16, crop 96, seed 42, Adam initial LR 0.001 (0.0001 after epoch 20 in each stage). An existing completed 3C checkpoint can also be used for independent testing. For unpaired testing omit `--paired`; PSNR/SSIM/LPIPS are not computed. Standard perceptual metric packages may download their trained metric weights on first use; these are not RetinexNet-3C source code.

```bash
python -m pip install -r requirements-metrics.txt
python standalone_train.py --dataset /path/RetinexNet-Dataset --model-root ./models
python standalone_test.py --dataset /path/RetinexNet-Dataset --weights ./models/RetinexNet-3C --output ./results/RetinexNet-Dataset --paired --metrics psnr ssim lpips niqe brisque pi loe reflectance-noise illumination-noise relit-noise enhanced-noise performance visual
```

<!-- TRAINING-LOSS-STANDARD -->
## Training losses and optimization

The first seven terms train DecomNet; the last two train RelightNet. 3C preserves coefficients while using three-channel illumination and channelwise gradients; see [workflow.py](workflow.py#L24-L41). Adam uses the configured LR (default 0.001) for the first 20 epochs of each stage, then one tenth. No GAN/discriminator.

| Loss / function | Weight | Purpose | Source |
|---|---:|---|---|
| recon_loss_low | 1.0 | Reconstructs the low-light image as R × L. | [model.py](model.py) |
| recon_loss_high | 1.0 | Reconstructs the normal-light image. | [model.py](model.py) |
| recon_loss_mutal_low | 0.001 | Cross-reconstructs low light with normal reflectance. | [model.py](model.py) |
| recon_loss_mutal_high | 0.001 | Cross-reconstructs normal light with low reflectance. | [model.py](model.py) |
| equal_R_loss | 0.01 | Encourages matching reflectance of the same scene. | [model.py](model.py) |
| Ismooth_loss_low | 0.1 | Edge-aware low-light illumination smoothness. | [model.py](model.py) |
| Ismooth_loss_high | 0.1 | Edge-aware normal-light illumination smoothness. | [model.py](model.py) |
| relight_loss | 1.0 | Matches enhanced RGB to the normal-light target. | [model.py](model.py) |
| Ismooth_loss_delta | 3.0 | Edge-aware regularization of relit illumination. | [model.py](model.py) |

Total losses: [model.py](model.py).
