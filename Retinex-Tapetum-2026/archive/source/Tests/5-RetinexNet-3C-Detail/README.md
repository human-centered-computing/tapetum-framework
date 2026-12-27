# Test 6.2 — RetinexNet-3C structural information
No Tapetum and no retraining of DecomNet. Frozen native 3C TensorFlow checkpoint is mapped to the existing equivalent PyTorch architecture for tensor inference.
  
- Input structural-information candidate: RGB-to-luminance → signed local high frequency → bounded local fine-residual noise proxy → energy-adaptive shrinkage. Suppressed residual is stored separately; neither is known ground-truth noise. Strong coherent edges may survive; some weak real detail may be suppressed.
- Illumination: RGB L → one-channel luminance → signed high frequency.
- Two independently switchable one-channel paths; choose one or both (three separate experiments). Reconstructor always consumes 5 channels (RGB R×L plus two maps; disabled path zeros), identical capacity and seed. Same training split, validation, test images and budget. No Tapetum branch.
- Default reference is the original low image (reconstruction, not proven denoising/enhancement). Optional exposure-matched normal reference is a paired proxy, not physically equivalent clean ground truth; never fed to inference. Report separately.
- Model files best.pt, last.pt and protocol.json are saved by dataset, source choice and experiment. Test saves float32 NPY and PNG previews, per-image metrics and report. Compare verifies matched samples, training allocation, config and frozen checkpoint before aggregating.
- The initial estimator is a test candidate inspired by the thesis's §7 noise-aware preservation proposals: estimate and subtract only noise-like components rather than suppress all high-frequency detail. No thesis edits.
- PSNR/SSIM/LPIPS plus signed luminance edge-HF error and MAE. No generalization or real denoising claim follows from the synthetic test alone.

Run: `python -m unittest test_detail` (from this folder). Colab selects train/test independently; never train automatically.
