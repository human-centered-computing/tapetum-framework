# Retinex-3C-Refinement-Tapetum-RGB-Spatial

For independent execution, copy the whole model family directory; see the [standalone instructions and source map](../README.md). This file preserves the historical experiment description.

Reference: [Retinex-3C-Refinement](../../RetinexNet-3C-Refinement/README.md), using its exact trained native 3C DecomNet and Wiener residual checkpoints. The historical [RetinexNet author source](https://github.com/weichen582/RetinexNet/blob/fdc15ebc179209d17c77371a825df351a5be3ff5/model.py) and [5.2 experiment code](https://github.com/human-centered-computing/tapetum-framework/tree/046ef6b1d94f39b7ea3537f1614b78d5afb9d3d8/Retinex-Tapetum-2026/source/Tests/5-RetinexNet-3C-Detail) are fixed references.

## Change
- Title: Joint RGB and spatial experiment
- Description: Replace RelightNet with both signed RGB attention and darkness-gated spatial amplification. Train both independent Tapetum branches together from fresh initial weights.
- Previous baseline: native DecomNet → RelightNet → RGB reconstruction → Wiener refinement.
- New pathway: frozen native DecomNet → Tapetum RGB-Spatial → RGB reconstruction → frozen exact Wiener refinement. Only this experiment's active Tapetum parameters learn. No other Tapetum run is a prerequisite.
- `workflow.py` fixes the mode to `both` using the [common verified launcher](../Common/launcher.py). The [common engine](../Common/swap_stable.py) contains the old/new and START/END, Title and Description blocks; its previous source is preserved independently. This run reads the same pinned Train/Validation/Test pairs and fixed checkpoints, writes separate mode-specific weights and test results, and rejects incompatible provenance.

## Training correction
The previous RGB session stopped in epoch 1 after a zero gradient was detected. This new protocol preserves the zero-gradient guard and adds saturation diagnosis, uses training loss on the pre-clamp residual sum (final test output still clamped), clips gradient norms to 1.0, sets Adam initial learning rate to 0.0001 for all cases, and preserves approved loss terms and weights. Use a new experiment ID; never silently resume old weights under the revised protocol. No new empirical result is claimed.

<!-- TRAINING-LOSS-STANDARD -->
## Training losses, active networks and optimization

RGB: signed RGB attention only; Spatial: darkness-gated spatial gain only; RGB-Spatial: both. Frozen 3C DecomNet and Wiener refiner are retained; Tapetum replaces RelightNet. Frozen weights are not updated. Adam default LR 0.0001, gradient clipping 1.0; training loss uses pre-clamp residual sum. No GAN/discriminator.

| Loss / function | Weight | Purpose | Source |
|---|---:|---|---|
| charbonnier_loss | 1.0 | Robust L1-like pixel error. | [`losses.py`:29](../Standalone/losses.py#L29) |
| ssim_loss | 0.35 | Structural similarity loss, 1 − SSIM. | [`losses.py`:46](../Standalone/losses.py#L46) |
| chroma_consistency_loss | 0.12 | Matches RGB chromaticity to the target. | [`losses.py`:83](../Standalone/losses.py#L83) |
| luminance-charbonnier | 1.0 | Charbonnier error on luminance. | [`losses.py`:29](../Standalone/losses.py#L29) |
| luminance-ssim | 0.35 | Structural similarity of luminance. | [`losses.py`:46](../Standalone/losses.py#L46) |
| illumination_smoothness_loss | 0.06 | Edge-aware illumination smoothness. | [`losses.py`:163](../Standalone/losses.py#L163) |

RGB suggested defaults are the first three terms; Spatial the last three; Both can combine them. CLI `--losses` explicitly requires selected terms and weights; all six are not compulsory in every run. Actual weights are recorded in the protocol. The legacy swap engine accepts only these six keys, even though the common pipeline exposes more.

Defaults: [`tapetum_pipeline.py`:41](../Common/tapetum_pipeline.py#L41); objective: [`tapetum_pipeline.py`:75](../Common/tapetum_pipeline.py#L75); active networks: [`swap_stable.py`:42](../Common/swap_stable.py#L42); correction: [`swap_stable.py`:48](../Common/swap_stable.py#L48).
