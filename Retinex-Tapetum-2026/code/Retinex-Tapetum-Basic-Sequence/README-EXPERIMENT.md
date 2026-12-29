# Retinex-Tapetum-Basic-Sequence

Güncel model adı: `Retinex-Tapetum-Basic-Sequence`. Refinement kapalı (Base-only). Eğitim / test: `standard_panel.py`; normal eğitim devam eder, reset tarihli yedekle baştan başlar. Aşağıdaki eski deney notları tarihsel bağlamdır.

# Retinex-Tapetum-Refinement — alpha ablation
Only residual amplitude is changed from 0.08 to 1.0. The frozen Base checkpoint comes from the validated 100-epoch Base stage. The final image still clamps to [0,1]. The residual network architecture, training data/split, crop, batch, seed and Adam settings are identical. Gradient and color weights default to zero, retaining original Charbonnier and SSIM. Run with a new output path:

```bash
python refinement_experiment.py --dataset /data/LOL-v1 --checkpoint /work/base-best.pt --out /work/refinement-alpha1 --alpha 1 --epochs 100 --gradient 0 --color 0
python standalone.py test --dataset /data/LOL-v1 --weights /work/refinement-alpha1 --output /work/results-alpha1 --paired --metrics psnr ssim lpips niqe brisque pi loe enhanced-noise --png
```

The training script verifies the frozen Base's Train/validation file hashes, freezes DecomNet/T/H and only trains the residual head, and checks frozen tensors exactly before promoting the run. Optional gradient/color loss experimental switches remain OFF for this controlled experiment. Test never influences training; it is run after the experiment. Existing checkpoints are never overwritten.

Latest agreed variant: `--mode linear` (default), raw convolutional residual without tanh or 0.08 multiplier. Original training objective uses the raw sum, while the final usable image is clamped to [0,1] as before. `EnhancedRaw.npy` retains the unconstrained sum and CSV reports fractions of channel values below zero and above one. Use `--mode tanh --alpha 1` only for the separate scale-only ablation.

New requested loss combination: `--ssim-weight 1 --edge-noise-weight 1 --mode linear --gradient 0 --color 0` (CLI default). This uses Charbonnier=1, SSIM=1, EdgeAwareNoiseLoss=1. For the earlier pure residual constraint ablation explicitly use `--ssim-weight 0.35 --edge-noise-weight 0`.

Latest full experiment: `--head cnn64 --mode linear --ssim-weight 1 --edge-noise-weight 1 --epochs 100` (CLI defaults). The new 13→64→64→3 CNN has 44,675 trainable parameters; zero-initialized last layer starts with no correction. The historical original head is available with `--head original` for ablation.

Colab training selector: "Tümünü yeniden eğit" runs both Base and the new 64-channel Refinement from scratch (100 + 100 defaults); "Yalnız Refinement yeniden eğit" selects a verified Base checkpoint and trains only the new head. Independent test and automatic Base/Enhanced measurements are retained.

Current canonical attention input is T22: low RGB + L + D + 15 RGB-derived channels; no R input. Old T25 weights are incompatible.
