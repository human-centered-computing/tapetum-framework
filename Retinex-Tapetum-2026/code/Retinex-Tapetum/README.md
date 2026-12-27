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
