# RetinexTapetum — Joint end-to-end model

Independent successor, for controlled comparison with RetinexNet. All trainable networks start from scratch and use one PyTorch optimizer, without external pretrained model weights.

## Main changes

1. Three-channel reflectance and illumination; RetinexNet-3C decomposition topology with the max-RGB auxiliary input omitted (RGB → 64 features, 9×9 head, five 3×3 layers, one six-channel output).
2. Replace RelightNet with positive RGB attention (sigmoid, [0,1]) and darkness-gated spatial enhancement: L'=L(1+ΛT). No attenuation.
3. Channelwise Wiener filtering of R and L, followed by signed high-frequency extraction and the existing 13-input-channel residual refiner, bounded at ±0.08.

[model.py](model.py) contains all model components directly. [joint_losses.py](joint_losses.py) defines the shared optimization objective, with explicit weights and no stage freezing. See the [Turkish README](README-TR.md) for the complete per-loss explanation.

| Group | Terms and coefficients |
|---|---|
| Decomposition | Low/high reconstruction 1 each, mutual low/high 0.001 each, illumination smoothness low/high 0.1 each, reflectance consistency 0.01 |
| RGB | Charbonnier 1, SSIM 0.35, chroma 0.12 |
| Spatial | Luminance Charbonnier 1, luminance SSIM 0.35, illumination smoothness 0.06 |
| Refinement | Charbonnier 1, SSIM 0.35 |

One Adam optimizer, default LR 0.0001, gradient clipping 1.0. No adversarial discriminator and no LPIPS training loss; LPIPS is a selectable test metric.

[workflow.py](workflow.py) trains and evaluates independently, with protocol-checked checkpoints and matching 8-bit metric conventions. [colab_ui.py](colab_ui.py) uses the shared project routing and adjustable defaults; optional intermediate PNGs in training and testing are for observation only. Resume uses checkpoint state, not pictures. Result weights go to `models/RetinexTapetum/<dataset>/checkpoints`, results to `results/RetinexTapetum/<dataset>`; Test mode uses a dated configurable run folder. Synthetic CPU training and test checks pass; real GPU training and integration in the common comparison selector are not yet verified.


Default shared feature width 64: 312,503 trainable parameters; width 32: 234,043, width 128: 614,575. Decomposition width is fixed at 64, with three-channel RGB input and outputs.
