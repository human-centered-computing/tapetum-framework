# Retinex-Tapetum

Original research model source copied byte-for-byte from TAPETUM/RetinexTapetum. Includes its native model, training, inference, metrics, dataset and settings. Does not include or claim the newer staged Tapetum mechanism results. Original checkpoints remain separate. No new experiments started.

<!-- TRAINING-LOSS-STANDARD -->
## Training losses and optimization

Original thesis model: end-to-end Adam with CosineAnnealingLR. Weights below are dataset-profile settings in config.py. LPIPS is a perceptual loss using a frozen network, not an adversarial discriminator. No GAN.

| Loss / function | Weight | Purpose | Source |
|---|---:|---|---|
| charbonnier_loss | 1.0 | Robust L1-like pixel error. | [`losses.py`:29](losses.py#L29) |
| ssim_loss | 0.35 | Structural similarity loss, 1 − SSIM. | [`losses.py`:46](losses.py#L46) |
| color_consistency_loss | 0.06 | Matches global RGB color means. | [`losses.py`:70](losses.py#L70) |
| chroma_consistency_loss | 0.12 | Matches chromaticity. | [`losses.py`:83](losses.py#L83) |
| attention_regularization | 0.012 | Regularizes attention map magnitude. | [`losses.py`:97](losses.py#L97) |
| edge_detail_loss | 0.04 | Preserves luminance edges. | [`losses.py`:117](losses.py#L117) |
| dark_region_chroma_noise_loss | 0.01 | Penalizes chroma gradient mismatch in dark regions. | [`losses.py`:126](losses.py#L126) |
| lpips_perceptual_loss | 0.08 | Perceptual difference; uses a frozen pretrained network when enabled. | [`losses.py`:147](losses.py#L147) |
| reconstruction low | 1.0 | Low-light R×L reconstruction. | [`losses.py`:205](losses.py#L205) |
| reconstruction high | 0.85 | Normal-light R×L reconstruction. | [`losses.py`:206](losses.py#L206) |
| reflectance consistency | 0.06 | Matches paired reflectance. | [`losses.py`:207](losses.py#L207) |
| illumination smoothness low | 0.08 | Low-light illumination smoothness. | [`losses.py`:208](losses.py#L208) |
| illumination smoothness high | 0.08 | Normal-light illumination smoothness. | [`losses.py`:209](losses.py#L209) |
| illumination smoothness enhanced | 0.06 | Enhanced illumination smoothness. | [`losses.py`:210](losses.py#L210) |

Objective: [`losses.py`:234](losses.py#L234); optimizer: [`train.py`:536](train.py#L536); config: [`config.py`:314](config.py#L314).

## Historical model: portable training and evaluation

This directory is **the distinct historical thesis model**, not the newer
RetinexTapetum joint comparison model. Copy the entire directory and install
its own dependencies. The portable runner applies explicit dataset/output
paths and device selection, then calls the unchanged original training loop,
model, loss and profile code without importing project siblings.

```bash
python -m pip install -r requirements.txt
python standalone.py train --dataset /path/to/dataset --output /path/to/new-checkpoints --profile LOL-v2 --variant Real_captured
python standalone.py test --dataset /path/to/dataset --weights /path/to/new-checkpoints --output /path/to/new-results --paired --metrics psnr ssim loe performance visual --png
```

Training needs matching exact filenames in `Train/Low` and `Train/Normal`;
paired evaluation uses matching stems in `Test/Low` and `Test/Normal`.
For unpaired evaluation omit `--paired`, give a low-light input folder or
dataset whose `Test/Low`/ `Low` folder contains the images, and select
reference-free metrics. Test accepts a trusted compatible `best.pth` directly
or its checkpoint directory. A new output path is mandatory; operations
do not overwrite existing files. Use `--resume` only with a compatible
portable protocol/last checkpoint. `--device cpu` or `--device cuda`
chooses the device; default is automatic. Historical profile and loss values
are unchanged by default. Optional `--epochs`, `--batch-size`, `--crop`,
`--base`, `--seed` and `--workers` select a distinct experiment.
Historical LPIPS training requires the standard AlexNet perceptual weights
in its package cache; the script does not automatically install model code.
`--without-lpips` is only an explicit smoke/ablation option, **not** the
original thesis objective or a comparable historical result. Optional NIQE,
BRISQUE and PI use `requirements-metrics.txt` and their standard metric
weight caches. These are evaluation/training loss dependencies, not the
Retinex-Tapetum enhancement model itself.

### Source provenance

- Original model, training, configuration, data, loss, inference and historical
  metric code remain byte-identical to
  [TAPETUM/RetinexTapetum at 682aa97](https://github.com/human-centered-computing/tapetum-framework/tree/682aa97988998a94ab1fa223bd5b1cea2d076a34/TAPETUM/RetinexTapetum).
  The default profile remains base 128, batch 2, crop 256, 120 epochs,
  Adam and cosine scheduling, with the original loss weights. The original
  `test.py` and `evaluate_metrics.py` retain their historical paths and
  protocol; portable users should invoke `standalone.py` instead.
- `standalone.py` adds path overrides and an explicit CLI, uses the original
  model and the same default RGB PNG export method, and records source,
  checkpoint and data SHA-256 receipts. It uses `weights_only=True` when
  loading inference model state. Original files are not rewritten.
- For standardized comparison, `standard_evaluate.py` is the exact evaluator
  from [c7cdef4](https://github.com/human-centered-computing/tapetum-framework/blob/c7cdef4a1ab0e470a675980b31d868dcb7a24aa6/Retinex-Tapetum-2026/source/Model-Evaluation/evaluate.py),
  SHA-256 `9b96a4c00db7519d968179529e7427c34b3f90a9d250e0ddd5920d54b628c023`.
  The optional relative luminance noise mask/proxy is copied from the
  [verified joint workflow 5c4c86d](https://github.com/human-centered-computing/tapetum-framework/blob/5c4c86db5533889de90a601a2d6f08d605462b64/Retinex-Tapetum-2026/code/RetinexTapetum/workflow.py).
  Standardized PNG metrics are not identical to the original thesis evaluator's
  float/padded SSIM protocol. Do not mix those numbers.

This standalone folder includes the repository’s original AGPL-3.0 license in [LICENSE](LICENSE). No new license is imposed by the packaging.
