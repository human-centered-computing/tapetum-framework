# Retinex-Tapetum

**Current comparison contract (T22):** direct reflectance removed from RGB attention, which receives low RGB (3), illumination RGB (3), darkness (1), RGB-derived features (15): 22→64→64→3. T25/HF26 descriptions below refer to historical releases. Spatial amplification and shared Refinement are unchanged.

**Current source layout (3.5):** [model.py](model.py) contains the decomposition, RGB attention, signed spatial strength and reconstruction. [shared_refinement.py](shared_refinement.py) supplies the standard 13→64→64→3 linear residual network and the common Wiener guide. [legacy_refinement.py](legacy_refinement.py) isolates the original residual/channel-gate and cnn64 implementations for explicitly selected compatibility modes; they are not the standard 3.5 head. Older T25/HF26 material below is historical, not the current architecture. The optional HF23 attention branch is experimental, not enabled in the comparison panel. Existing checkpoints must continue to use their original SHA-pinned source; this source cleanup is not a checkpoint migration.


Güncel model adı: `Retinex-Tapetum`. Refinement içeren model. Eğitim / test: `standard_panel.py`; normal eğitim devam eder, reset tarihli yedekle baştan başlar. Aşağıdaki eski deney notları tarihsel bağlamdır.

# RetinexTapetum — Joint end-to-end model

**Dataset profiles and Optuna:** common defaults in config/config.py, dataset-specific literal files such as config/config-lolv1.py. The training and test model selectors are independent; same-dataset results are flat-named under results, cross-dataset under resultcross/RetinexTapetum/<trained>/<tested> (with profile suffix if needed). Search trains only on the training partition; fixed validation chooses SSIM first, LPIPS second with SSIM guard, then PSNR with both guards. Optional HPO publishes the data-only config after all three phases; the source profile and trained checkpoint remain separate.

**Optional staged training:** separate RetinexTapetum-Staged paths. First train DecomNet/T/H alone against paired normal images (100 epochs default), select the best validation Base checkpoint, freeze all three, then train only the previously untrained Refinement against the same normal target (100 additional epochs default). Automatic tests evaluate both Base and final outputs; joint V7 data are never overwritten.


**Historical noise-aware training (v7):** RGB attention returns to the 25-channel v5 layout (377,879 parameters). The existing signed Wiener detail is used only in Refinement. A paired edge-aware noise loss with weight 0.05, evaluated on the pre-refinement Base, compares luminance high-pass in flat regions and signed luminance gradients around edges. Detached decomposition/context and reference masks isolate this new auxiliary gradient to T and H. All previously used losses and weights stay the same. Exact historical HF26 and V5 checkpoints remain supported for inference only; no automatic migration.

Independent successor, for controlled comparison with RetinexNet. All trainable networks start from scratch and use one PyTorch optimizer, without external pretrained model weights.

## Main changes

1. Three-channel reflectance and illumination; RetinexNet-3C decomposition topology with the max-RGB auxiliary input omitted (RGB → 64 features, 9×9 head, five 3×3 layers, one six-channel output).
2. Replace RelightNet with RGB attention (sigmoid, [0,1]) and signed spatial strength (tanh, [-1,1]). For each pixel, H, G and Λ are single-channel: G=min_RGB(L) if H<0, otherwise G=1−max_RGB(L); Λ=H×G. This conservative shared budget prevents any RGB channel exceeding its bounds, while T supplies color-specific weighting. The enhanced illumination is L'=L+Λ×T. This allows darkening and brightening while keeping L' in [0,1].
3. Channelwise Wiener filtering of R and L, followed by signed high-frequency extraction, which feeds RGB attention and the existing 13-input-channel residual refiner, bounded at ±0.08.

[model.py](model.py) defines decomposition, attention, spatial amplification and reconstruction; current and historical refinement heads live in their separate files. [joint_losses.py](joint_losses.py) defines the shared optimization objective, with explicit weights and no stage freezing. See the [Turkish README](README-TR.md) for the complete per-loss explanation.

| Group | Terms and coefficients |
|---|---|
| Decomposition | Low/high reconstruction 1 each, mutual low/high 0.001 each, illumination smoothness low/high 0.1 each, reflectance consistency 0.01 |
| RGB | Charbonnier 1, SSIM 0.35, chroma 1 |
| RGB Tapetum (isolated auxiliary) | SSIM 0.65, confidence-weighted feasible T target 1, Lab chroma 1, color residual 0.1, multiscale signed RGB gradient 0.2 |
| Spatial | Luminance Charbonnier 1, luminance SSIM 0.35, illumination smoothness 0.06, detached spatial target 0.5 |
| Refinement | Charbonnier 1, SSIM 0.35 |

One Adam optimizer, default LR 0.0001, gradient clipping 1.0. No adversarial discriminator and no LPIPS training loss; LPIPS is a selectable test metric.

[workflow.py](workflow.py) trains and evaluates independently, with protocol-checked checkpoints and matching 8-bit metric conventions. [colab_ui.py](colab_ui.py) uses the shared project routing and adjustable defaults; optional intermediate PNGs in training and testing are for observation only. Resume uses checkpoint state, not pictures. Result weights go to `models/RetinexTapetum/<dataset>/checkpoints`, results to `results/RetinexTapetum/<dataset>`; Test mode uses a dated configurable run folder. Synthetic CPU training and test checks pass; real GPU training and integration in the common comparison selector are not yet verified.


**Width64 capacity variant (v5):** 377,879 trainable parameters at default base 64 (previous V4: 292,679; +85,200). T: 25→64→64→3, H: 12→64→64→64→64→1; only hidden widths changed. The three-channel DecomNet remains width 64, the residual refiner remains unchanged (default width 32); the one-channel H/G/Λ, RGB T output and illumination equations do not change. Training loss protocol `joint-rgb-tapetum-structure-chroma1-v2` uses chroma consistency 1 rather than 0.12; all other terms remain unchanged, with auxiliary gradients isolated to the T CNN. This new architecture needs a fresh controlled training run; the prior V4 checkpoint and reference outputs remain historical.

**Historical signed Wiener detail input (v6):** T now uses 26→64→64→3 channels; its 26th input is the existing one-channel signed Wiener high-frequency map, computed from the low-input-derived R and L at the current crop/full-image resolution. The nine global low-image statistics still come from the entire low-light input before training crops. The same signed feature is detached in the RGB-only auxiliary path, preserving its gradient isolation. All existing weights (including chroma consistency = 1), H/G/Λ, residual refiner and illumination equation stay unchanged. Default trainable parameters: 378,455 (+576 over v5). Architecture `joint-3c-rgb-wiener-single-lambda-rich-h-global-attention-width64-hf26-v6` requires distinct training; the exact historical v5 source and checkpoint remain supported by their original protocol, and an explicit `attention_high_frequency=False` constructor retains the old 25-channel tensor layout for dedicated historical loaders. No automatic weight adaptation or silent load is allowed.

## Portable model folder (without Colab UI or project siblings)

Copy this entire `RetinexTapetum` directory to an independent location. Python
3.9+ (subject to PyTorch platform support), PyTorch, and the packages in
`requirements.txt` are sufficient for training and basic evaluation.
`requirements-metrics.txt` adds LPIPS and PyIQA-dependent metrics. These are
ordinary dependencies; learned quality metrics may need their package weights
in the standard cache. The model training itself downloads no external weights
or sibling model source.

The dataset must contain `Train/Low`, `Train/Normal`, `Test/Low`, `Test/Normal`
with matching image stems within each paired split. Use separate, new output
directories:

```bash
python -m pip install -r requirements.txt
python standalone.py train --dataset /path/to/dataset --output /path/to/new-checkpoints --epochs 100 --batch-size 16 --crop 96 --seed 42 --base 64 --lr 0.0001
python standalone.py test --dataset /path/to/dataset --weights /path/to/new-checkpoints --output /path/to/new-results --paired --metrics psnr ssim loe performance visual --png
```

Both commands automatically choose CUDA when available, otherwise CPU; use
`--device cpu` or `--device cuda` explicitly if needed. For unpaired data omit
`--paired` and select reference-free metrics. To enable LPIPS, NIQE, BRISQUE
or PI, install the optional metric dependencies and prepare their caches.
Existing outputs are refused unless you explicitly pass the workflow's
`--overwrite` flag; resume requires a matching protocol. The Jupyter/Colab
project panel remains optional and is not invoked by this entry point.

### Source and reproducibility

- Historical baseline before the current global-attention update was revision
  [5c4c86d](https://github.com/human-centered-computing/tapetum-framework/tree/5c4c86db5533889de90a601a2d6f08d605462b64/Retinex-Tapetum-2026/code/RetinexTapetum).
  The earlier local copy had widths 32/128; only those verified default
  differences were synchronized to 64, before the global-attention change.
- The decomposition topology was adapted from the RetinexNet-3C experimental
  model; the PyTorch implementation is directly present in `model.py`.
  No runtime patching or reference model import is used. The original
  [RetinexNet source](https://github.com/weichen582/RetinexNet/tree/fdc15ebc179209d17c77371a825df351a5be3ff5)
  is the upstream scientific reference; the independent PyTorch architecture
  is not a copy of its TensorFlow executable.
- `evaluate_metrics.py` is the byte-identical common evaluator from
  [c7cdef4](https://github.com/human-centered-computing/tapetum-framework/blob/c7cdef4a1ab0e470a675980b31d868dcb7a24aa6/Retinex-Tapetum-2026/source/Model-Evaluation/evaluate.py);
  SHA-256 `9b96a4c00db7519d968179529e7427c34b3f90a9d250e0ddd5920d54b628c023`.
- The earlier portable packaging added only `standalone.py`, dependency lists and documents
  outside the verified training-source hashes. Checkpoint protocol checks
  remain unchanged. A checkpoint from a different historical source revision
  is rejected instead of silently modifying its recorded provenance.

This standalone folder includes the repository’s original AGPL-3.0 license in [LICENSE](LICENSE). No new license is imposed by the packaging.


The spatial strength H has one channel per pixel; its positive or negative value is broadcast over the RGB illumination budget before applying RGB attention T.

## Global RGB attention update (2026-12-28)

The historical pre-width64 TapetumAttention used 25→32→32→3 channels, 3×3, 3×3 and 1×1 convolutions, LeakyReLU(0.1), sigmoid, and 16,579 trainable parameters. Full low-image context is computed before crop; inference derives it from the input. RGB loss adds 0.10 MSE(T, T*), where T* is the detached clipped feasible target. The product L+Λ×T is preserved; the newer shared-budget variant uses a single-channel G and Λ. The 15-image exploratory pilot used frozen R/L/H/refinement; this integrated joint training is not the same experiment and has no full-training result yet. The architecture ID is new; historical checkpoint protocols are rejected.

- Formula-labelled four-column previews: `map_preview.py` creates `Preview-Formulas.png` from existing PNG/NPY without altering model outputs. It labels H, 1−L, signed gate G, Λ=H×G, T, Λ×T, and Lₜ=L+Λ×T; raw NPY formula residual and min/max/std are shown. Run `python map_preview.py /path/to/TrainingVisuals` to render existing results.

## Spatial H CNN update

LambdaMap now uses 4→32→32→1 (3×3, dilation-2 3×3, 1×1, LeakyReLU 0.1, Tanh). The illumination equations and RGB Attention are unchanged. A detached confidence-weighted signed least-squares H target with fixed R/L/T is added to Spatial loss (0.5). The isolated T=1, no-refinement pilot improved 15-image LOL-v1 PSNR 8.7228→17.6635 and SSIM 0.5533→0.7029, with H spatial std 0.00409→0.08349. Joint retraining is required.


## Contrast-rich spatial H (v4)

Historical V4 H used 12→48→48→48→48→1 (3×3 dilation 1, 2, 4, 1; 1×1 output; LeakyReLU 0.1; tanh). Inputs: RGB L, darkness D, log-luminance and two local contrasts of L, edge magnitude, normalized log-L and log-luminance/two local contrasts of low X. All cues are derived from the low input; physical L, shared signed single-channel G and Λ, RGB T, and the joint loss are unchanged. A fixed-R/L/T, no-refinement pilot selected this candidate on held-out training validation crops; on 15 LOL-v1 tests H std increased 0.00886→0.02796, PSNR 18.2818→18.3033 and SSIM 0.75541→0.75469. This is not evidence of a full joint quality improvement; retrain and compare under the same protocol. The new architecture rejects historical checkpoints.

## Fixed-checkpoint test network switches

The existing test panel independently enables RGB Attention (T), spatial amplification (H), Residual Refinement, and Wiener High Frequency. All four default ON, which calls the unchanged model forward. DecomNet is always active; no optimizer, retraining, parameter editing, or change to the checkpoint is involved. T OFF substitutes T=1. H OFF with T ON substitutes H=+1 and the shared headroom; T and H both OFF substitute H=0 and preserve L_t=L. Refinement OFF substitutes zero residual. Wiener High Frequency OFF passes a zero signed feature to both HF26 RGB attention and Refinement. On historical 25-channel checkpoints it only changes Refinement. If neither consumer is active, it only affects the exported map. With all four OFF, the result is R×L.

The test checkpoint selector lists completed sibling backups; archived tests use their own checkpoint-suffixed destination and do not replace the current checkpoint or results. Each non-full subset is written as a separate sibling `-Ablation-T{0|1}-H{0|1}-R{0|1}-W{0|1}` folder and records selected networks, bypass semantics, exact checkpoint hash and inference source. Intermediate PNGs default ON, and the map picker optionally selects named maps. Input, reference (if paired), and Enhanced always save. Selected maps in ablations/custom exports include raw NPY and clearly marked bypass placeholders. Known historical width64-v5 checkpoints are accepted only for evaluation with exact architecture, loss protocol and recorded source digests; training resume compatibility remains strict.

Portable CLI: add any of `--disable-rgb-attention`, `--disable-spatial-amplification`, `--disable-refinement`, `--disable-wiener-high-frequency` to a test command. With `--png`, optional `--maps Reflectance Illumination RGBAttentionMap` exports selected maps only.
