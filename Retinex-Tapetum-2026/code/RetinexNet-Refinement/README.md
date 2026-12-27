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
