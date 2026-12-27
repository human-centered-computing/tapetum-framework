# RetinexNet-3C-Refinement-Tapetum

Three independent ablation variants: RGB, Spatial, RGB-Spatial. Common frozen baseline references the separate 3C and refinement source folders. Real training results must be measured independently; original Retinex-Tapetum remains a separate model.

<!-- TRAINING-LOSS-STANDARD -->
## Training losses, active networks and optimization

RGB: signed RGB attention only; Spatial: darkness-gated spatial gain only; RGB-Spatial: both. Frozen 3C DecomNet and Wiener refiner are retained; Tapetum replaces RelightNet. Frozen weights are not updated. Adam default LR 0.0001, gradient clipping 1.0; training loss uses pre-clamp residual sum. No GAN/discriminator.

| Loss / function | Weight | Purpose | Source |
|---|---:|---|---|
| charbonnier_loss | 1.0 | Robust L1-like pixel error. | [`losses.py`:29](Common/Reference/losses.py#L29) |
| ssim_loss | 0.35 | Structural similarity loss, 1 − SSIM. | [`losses.py`:46](Common/Reference/losses.py#L46) |
| chroma_consistency_loss | 0.12 | Matches RGB chromaticity to the target. | [`losses.py`:83](Common/Reference/losses.py#L83) |
| luminance-charbonnier | 1.0 | Charbonnier error on luminance. | [`losses.py`:29](Common/Reference/losses.py#L29) |
| luminance-ssim | 0.35 | Structural similarity of luminance. | [`losses.py`:46](Common/Reference/losses.py#L46) |
| illumination_smoothness_loss | 0.06 | Edge-aware illumination smoothness. | [`losses.py`:163](Common/Reference/losses.py#L163) |

RGB suggested defaults are the first three terms; Spatial the last three; Both can combine them. CLI `--losses` explicitly requires selected terms and weights; all six are not compulsory in every run. Actual weights are recorded in the protocol. The legacy swap engine accepts only these six keys, even though the common pipeline exposes more.

Defaults: [`tapetum_pipeline.py`:41](Common/tapetum_pipeline.py#L41); objective: [`tapetum_pipeline.py`:75](Common/tapetum_pipeline.py#L75); active networks: [`swap_stable.py`:42](Common/swap_stable.py#L42); correction: [`swap_stable.py`:48](Common/swap_stable.py#L48).
