# Joint ablations (Section 6)

[Turkish](README-TR.md)

One switchable jointly optimized PyTorch model; eight independently initialized configurations plus one explicit normal-Relight control. This folder is runnable without sibling code. The full joint RetinexTapetum existing run remains untouched; the all-ON variant reproduces its architecture and objective.

| Variant | Active trainable blocks | Illumination update |
|---|---|---|
| decom | DecomNet only | L (unchanged) |
| rgb | DecomNet + RGB Tapetum | L × (1 + λmax × D × T) |
| spatial | DecomNet + Spatial Tapetum | L × (1 + learned Λ) |
| rgb-spatial | DecomNet + both Tapetum blocks | L × (1 + Λ × T) |
| refinement | DecomNet + Refinement | L (unchanged), then residual correction |
| rgb-refinement | DecomNet + RGB + Refinement | L × (1 + λmax × D × T), then residual correction |
| spatial-refinement | DecomNet + Spatial + Refinement | L × (1 + Λ), then residual correction |
| rgb-spatial-refinement | all active components | L × (1 + Λ × T), then residual correction |
| relight-refinement | DecomNet + standard RelightNet + Wiener-guided Refinement | RelightNet(R,L) |
| full reference | existing joint RetinexTapetum | L × (1 + Λ × T), then residual refinement |

D is the darkness prior (1 minus illumination luminance, clamped to [0,1]). The RGB-only fixed multiplier is λmax × D, not a second learned branch. Spatial-only uses T=1. Refinement runs only when selected; all OFF reconstructs R×L with no separate enhancement network. With both Tapetum switches OFF and Refinement ON, a bounded learned residual corrects R×L. Absent learned map slots are zero for all Refinement configurations. The explicit normal RelightNet control is only allowed when both Tapetum switches are OFF and Refinement is ON; it is never silently enabled. Relight uses its original three-channel L1 reconstruction + 3 × Retinex illumination smoothness; refinement uses the existing joint loss and architecture with zero placeholders for its two absent Tapetum maps. The normal RelightNet output is linear, not constrained to positive amplification, as in RetinexNet-3C. All variants include joint decomposition losses. No parameters are frozen; one Adam optimizer updates all active blocks; one checkpoint stores model and optimizer. The first training batch checks nonzero finite gradients in each active module.

**Controlled comparison:** the shared DecomNet uses 3 RGB input channels, 64 features, one 9×9 convolution, five 3×3 feature convolutions, and one 6-channel output; this exactly follows the full joint reference, NOT the older staged RetinexNet-3C's 4-channel max-RGB input. RelightNet is the PyTorch port of that staged model's normal Relight topology (including TensorFlow-style SAME stride padding, nearest-neighbor resize, skip/feature concatenation); initialization and training framework are distinct from the staged TensorFlow model. The explicit Relight control is therefore a controlled joint alternative with a shared RGB-only decomposition, not the staged baseline itself. The refinement is common to the full joint model; no separate staged refinement implementation is substituted. Comparing against the staged results is descriptive: their training budget/order, framework and input differ. This section does not isolate every objective change from every architecture change.

The independent high-frequency switch is ON by default. Use --no-high-frequency for both training and test to zero only the Wiener-derived high-frequency input to Refinement. Without Refinement the switch has no effect and is recorded as not applicable. Darkness prior is always computed; the architecture, parameter count and remaining input maps do not change, including the Wiener-clean reflectance/illumination. Full ON directly uses the copied original forward and objective, preserving exact computation.

The independent explicit Spatial darkness gate is also ON by default. With Spatial selected, --no-darkness-gate replaces the multiplicative darkness factor D in Λ with 1. The learned Spatial network still receives the darkness prior as an input feature, and RGB keeps its existing darkness features; this isolates the explicit gate, not the prior. Without Spatial, the gate is not applicable and has no effect (including RGB-only). The gate setting is stored and validated at test time.

## Run

Install the CPU/CUDA-appropriate torch build and requirements in your environment. For learned quality metrics install requirements-metrics.txt too; optional weights may need a separate download/cache. The dataset contains matching names in Train/Low, Train/Normal and Test/Low, Test/Normal. Defaults: width 64, crop 96, batch 16, 100 epochs, lr 1e-4, seed 42, lambda_max 1.35; the 90/10 training/validation split and patch order follow the full reference.

    python -m pip install -r requirements.txt
    python workflow.py train --variant rgb --dataset /data/RetinexNet-Dataset --output /runs/joint-rgb --device cuda --png
    python workflow.py test --variant rgb --dataset /data/RetinexNet-Dataset --weights /runs/joint-rgb --output /results/joint-rgb --paired --metrics psnr ssim lpips niqe brisque pi loe reflectance-noise illumination-noise relit-noise enhanced-noise visual --device cuda --png

Repeat with any variant name and unique output directories. The test selector, high-frequency and darkness-gate settings must match the checkpoint switch configuration exactly. For paired evaluation use the exact same test images as the full joint reference. Trainable parameter counts are recorded automatically in summary.csv; no FPS or inference timing is measured. PNG exports are intermediate display aids; test PSNR/SSIM and other quality metrics use the common 8-bit image convention. The noise measure is the shared relative luminance RMS proxy on a common input mask, not a physical sensor noise measurement. Protocol receipts include source hashes, variant, settings, image hashes, checkpoint hash and metric provenance. Existing results are protected unless explicitly overwritten. Interrupted training may use --resume with identical settings and matching source fingerprints; optionally --backup with explicit --overwrite retains the old result.

## Provenance

Components are copied from this project's RetinexTapetum model (joint_reference.py = model.py), joint_losses.py, losses.py and config.py; the current source hashes are captured per run. This package does not depend on them outside its own folder. workflow.py was adapted from the same model's workflow (variant selector, missing intermediates, active gradient check, parameter count, no timing); objective.py uses precisely the individual full joint-loss groups plus the original normal Relight loss; model.py implements the ablations and ports the project's RetinexNet-3C/model.py RelightNet topology. evaluate_metrics.py is the unchanged common evaluator at pinned revision c7cdef4a1ab0e470a675980b31d868dcb7a24aa6. The existing project AGPL-3.0 license and RetinexNet attribution apply: Chen Wei, Wenjing Wang, Wenhan Yang, Jiaying Liu, “Deep Retinex Decomposition for Low-Light Enhancement,” BMVC 2018; <https://github.com/weichen101/RetinexNet>. Published research: record differences honestly, including the decomposition input, active loss groups, and the absence of refinement whenever that switch is OFF.
