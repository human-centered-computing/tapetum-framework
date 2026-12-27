# RetinexNet-Refinement

Freeze the completed, original single-channel RetinexNet DecomNet and RelightNet checkpoint. Train only the exact same Wiener-guided bounded residual branch as RetinexNet-3C-Refinement using the same input slots, loss, Train/validation split and metrics. The verified historical workflow is adapted only to validate channels=1 and instantiate the original author graph. Its repeated illumination view serves the identical 18-channel auxiliary input architecture; native illumination/relight outputs are saved as single-channel images and arrays.

Canonical weights: `models/RetinexNet-Refinement/<dataset>/checkpoints`; results: `results/RetinexNet-Refinement/<dataset>`. Test mode uses an isolated run below tests. The original RetinexNet checkpoint is read only. No training or evaluation starts when the Colab panel opens. Actual trained checkpoints and GPU execution must be validated in Colab.
