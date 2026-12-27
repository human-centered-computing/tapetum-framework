# Model Evaluation

This module separates model-specific inference/training from common result measurement. It records Original Default (author weights/settings) and Custom Comparison (project-specific settings), without overwriting past checkpoints or results.

## Start / Colab

Fetch this directory and the required canonical model sources at a **pinned Git commit**. Run `colab_ui.show()` to expose the Start form. Select dataset, model(s), mode, operation, metric flags and save location. The settings populate per model; Original Default settings are not editable. The form initially does not download, train or test. Start performs the selected action. Plans validate source revision and available checkpoint evidence; unsupported routes explain why they cannot run rather than falling back to a different model. For existing outputs, select the actual Enhanced directory for each model and Evaluate existing results.

The author-source reference cards are [English](REFERENCE-CARDS.md) and [Turkish](REFERENCE-CARDS-TR.md). They separate author-published results and independent reported results; author reference-assisted evaluation is not the same as input-only inference. The source and settings of every actual run must be recorded. Model-specific defaults may differ in epochs, loss equations, input resizing, schedules, checkpoint selection and supervision; these differences belong in the thesis limitations.

## Common metrics

```bash
python evaluate.py --manifest example_manifest.json --output new-results --metrics psnr ssim lpips niqe brisque loe --visual 3
```

The new output directory must not exist. Per-image RGB output images use strict relative-stem key alignment with the low-light and, when paired, normal-light folders. No silent resizing, missing-image skipping, or reference-based adjustment. PSNR and SSIM use 8-bit RGB exports, normalized to [0,1]; SSIM is 11x11 Gaussian, valid window, population covariance. This protocol is intentionally labeled separately from historic raw-float or zero-padded SSIM; no existing results are rewritten. LPIPS AlexNet version 0.1 follows the [original implementation](https://github.com/richzhang/PerceptualSimilarity). NIQE/BRISQUE use [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) defaults. LOE here is explicitly **input-relative normalized lightness ordering disagreement** in [0,1], not the unnormalized author score; it needs the low input, not a normal reference. Full-reference metrics are N/A when ground truth is absent. Metric dependency failures are errors, not zero or fabricated results.

Dependencies for PSNR/SSIM/LOE and montage: NumPy, Pillow, scikit-image. Optional LPIPS requires PyTorch and lpips with its pretrained metric weights; optional NIQE/BRISQUE require pyiqa and its metric assets. For reproducibility, package versions are recorded in each run. Do not replace model weight requirements with random weights. A genuine performance benchmark must supply source commit, hardware, input shape, measurement protocol and sample count; FPS derives only from documented inference latency. Benchmark differences are disclosed, not normalized away.

Outputs: `per_image.csv`, `summary.csv`, `protocol.json`, image SHA-256 manifest, optional labeled montages, and `complete.json` only after successful completion. Existing results and model files are not modified. No failed or incomplete runs are silently marked complete.

## Run metadata

See `models/5/<model>/<dataset>/checkpoints/<run>` (Drive). A Git directory placeholder does not indicate a trained model. Separate Original and Custom run folders. RetinexNet-family archives may have absolute checkpoint pointers; copying alone does not prove retrievability. Record training/evaluation dataset split, model source commit, every changed option, checkpoint digest, input-only vs reference-assisted protocol, output hashes and model-specific limitations.

## Validation

Run `python -m unittest test_evaluate test_adapters`. Synthetic tests check alignment, exact match, paired/unpaired handling, and planner safeguards. Real GPU inference and author weights must be verified individually; no measured score is implied by these tests.
