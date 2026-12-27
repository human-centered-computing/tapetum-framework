# RetinexNet-3C-Refinement-Tapetum

Three controlled Tapetum variants derived from RetinexNet → RetinexNet-3C → RetinexNet-3C-Refinement: **RGB**, **Spatial**, and **RGB-Spatial**. Each replaces the prior RelightNet with the selected Tapetum mechanism; native 3C decomposition and Wiener residual refinement are held frozen. The three modes do not train one another.

## Independent execution

Copy this **whole model family directory** (including `Standalone/`). No other project source folder, GitHub source download, or Colab cell is needed to execute `standalone.py`. The older Colab-oriented wrappers under `RGB/`, `Spatial/`, `RGB-Spatial/` and `Common/` are preserved unchanged. Compatible frozen weights, matched data and earlier evaluation outputs are explicit data inputs, not source dependencies.

```bash
python -m pip install -r requirements.txt
python standalone.py --verify-only
python standalone.py --help
python standalone.py --mode rgb --train --test \
  --dataset /data/paired --frozen /data/weights/RetinexNet-3C \
  --refiner /data/weights/wiener-hf --native-test /data/results/RetinexNet-3C \
  --baseline /data/results/wiener-hf --cache /work/cache \
  --models /work/models --output /work/results \
  --epochs 120 --lr 0.0001 --losses '{"charbonnier":1.0,"ssim":0.35,"chroma":0.12}' \
  --metrics psnr ssim noise performance visual
```

For `spatial`, the established selectable loss set is `{"luminance-charbonnier":1.0,"luminance-ssim":0.35,"illumination-smoothness":0.06}`; for `both`, select the two sets together for the combined experiment. Use explicit `--train` / `--test`; `--compare --baseline … --output …` compares completed results without retraining. The original engine defaults to CUDA if available, otherwise CPU, and inherits crop, batch and seed from the matching refiner protocol. LPIPS is optional (`--metrics ... lpips`) and may require the usual pretrained perceptual metric weights, not any other experiment's model source.

### Required compatible data

- `--dataset`: paired `Train/Low`, `Train/Normal`, `Test/Low`, `Test/Normal` with matching image names.
- `--frozen`: completed native RetinexNet-3C checkpoint folder with `complete.json`, Decom and Relight checkpoint shards; training fingerprint must match the dataset.
- `--refiner`: completed frozen Wiener-HF refiner with `best.pt` and `complete.json`; **exactly the Low + Structure inputs** (`['low','structure']`, 22 input channels). An all-inputs or different refiner is not the same scientific condition and is rejected. The legacy checkpoint provenance includes absolute checkpoint-prefix strings; preserve the recorded paths or generate a matching baseline on the destination machine. No prior metadata is silently rewritten.
- `--native-test`: original full 3C test-output layout containing `complete.json` with test fingerprints and training protocol, plus each image's saved `Reflectance.npy` and `Illumination.npy`.
- `--baseline`: the corresponding older Wiener-HF evaluation layout with `complete.json` and `per_image.csv`. Matching test fingerprints, refiner digest and provenance are required.

Both prerequisite workflows are bundled. Run `python native_workflow.py --help` and `python Standalone/Tests/5-RetinexNet-3C-Detail/wiener_workflow.py --help`. The native helper supplies the verified local source automatically (omit `--upstream-cache`) and handles TensorFlow CPU device-description metadata without changing the historical model or source hash. For the refinement CLI explicitly pass `--upstream-cache Standalone/upstream_model.py`. Use the same dataset, 3C channels, crop/batch/seed and Low + Structure inputs. Do not use a different all-inputs refinement checkpoint or change its protocol to force acceptance.

### Actual scientific changes and source locations

| File / function | Established difference relative to the preceding model |
|---|---|
| [`Standalone/Tests/7-Tapetum-Pipeline/tapetum_pipeline.py`](Standalone/Tests/7-Tapetum-Pipeline/tapetum_pipeline.py) / `Pipeline.forward` | RGB attention, spatial gain or their combination replaces RelightNet; the inactive branch contributes a fixed neutral/constant control. |
| [`Standalone/model_signed.py`](Standalone/model_signed.py) / `SignedAttention.forward`, `signed_illumination` | Historical signed RGB attention for this ablation family; this is **not** the positive-only joint RetinexTapetum model. |
| [`Standalone/Tests/8-Tapetum-Swap/swap_stable.py`](Standalone/Tests/8-Tapetum-Swap/swap_stable.py) / `configure`, `predict` | Train only selected Tapetum branch(es), freeze exact 3C DecomNet and Wiener residual refiner; clip output for inference, train the unclipped residual sum. |
| Same file / `train`, CLI | Adam LR 0.0001, gradient norm bound 1.0 and saturation diagnostics; existing revised experimental protocol. |
| `standalone.py`, `Standalone/sources.json`, `requirements.txt` | Packaging only: SHA-256 verified, byte-exact local source files, explicit inputs and launch; no scientific change. |

The original [RetinexNet MIT source](https://github.com/weichen582/RetinexNet/blob/fdc15ebc179209d17c77371a825df351a5be3ff5/model.py) is bundled with its [license](Standalone/LICENSE-RetinexNet). The [source manifest](Standalone/sources.json) records each exact source path, commit and SHA-256. It retains the previously verified swap engine, frozen graph and fixed refiner; the old legacy-shaped directory is internal solely to preserve these source fingerprints. No old model is treated as the new joint RetinexTapetum. Run `python -m unittest test_standalone` for isolated-source/tamper checks and synthetic CPU branch/frozen-refiner tests. An isolated synthetic CPU end-to-end test passed with TensorFlow 2.16.2 and PyTorch 2.2.2: actual native Decom/Relight training and restoration, Low + Structure Wiener refinery training/restoration, RGB/Spatial/Both training and inference (one epoch each, four training and two test pairs), and four-model comparison. PSNR, SSIM, noise and visual outputs were verified; LPIPS, GPU and real-dataset runs were not tested.

<!-- TRAINING-LOSS-STANDARD -->
## Training losses, active networks and optimization

RGB: signed RGB attention only; Spatial: darkness-gated spatial gain only; RGB-Spatial: both. Frozen 3C DecomNet and Wiener refiner are retained; Tapetum replaces RelightNet. Frozen weights are not updated. Adam default LR 0.0001, gradient clipping 1.0; training loss uses pre-clamp residual sum. No GAN/discriminator.

| Loss / function | Weight | Purpose | Source |
|---|---:|---|---|
| charbonnier_loss | 1.0 | Robust L1-like pixel error. | [`losses.py`:29](Standalone/losses.py#L29) |
| ssim_loss | 0.35 | Structural similarity loss, 1 − SSIM. | [`losses.py`:46](Standalone/losses.py#L46) |
| chroma_consistency_loss | 0.12 | Matches RGB chromaticity to the target. | [`losses.py`:83](Standalone/losses.py#L83) |
| luminance-charbonnier | 1.0 | Charbonnier error on luminance. | [`losses.py`:29](Standalone/losses.py#L29) |
| luminance-ssim | 0.35 | Structural similarity of luminance. | [`losses.py`:46](Standalone/losses.py#L46) |
| illumination_smoothness_loss | 0.06 | Edge-aware illumination smoothness. | [`losses.py`:163](Standalone/losses.py#L163) |

RGB suggested defaults are the first three terms; Spatial the last three; Both can combine them. CLI `--losses` explicitly requires selected terms and weights; all six are not compulsory in every run. Actual weights are recorded in the protocol. The legacy swap engine accepts only these six keys, even though the common pipeline exposes more.

Defaults: [`tapetum_pipeline.py`:41](Common/tapetum_pipeline.py#L41); objective: [`tapetum_pipeline.py`:75](Common/tapetum_pipeline.py#L75); active networks: [`swap_stable.py`:42](Common/swap_stable.py#L42); correction: [`swap_stable.py`:48](Common/swap_stable.py#L48).

## Primary current 5.3: independently trained Tapetum and refinement

This protocol uses the current RetinexNet-Dataset and frozen pretrained 3C DecomNet.
The RelightNet checkpoint is verified as part of the original native checkpoint
identity, but RelightNet is **not executed**. No 5.2 refinement weights enter the experiment.

1. **Tapetum:** three independent RGB, Spatial, and Both Tapetum-only variants, 100 epochs each.
   `T∈[0,1]`, positive-only `Lt=L*(1+D*strength*T)`, 64 feature channels,
   unchanged branch losses. Train on the raw reconstruction; evaluate the clipped
   output `R*Lt`. No refinement computation or refinement parameters are used.
2. **Refinement:** only after those three variants finish, restore the exact best **Both** Tapetum checkpoint, freeze the two
   branches and native DecomNet. Train a **fresh** 32-width residual head for 100
   epochs with the original 5.2 Charbonnier=1 and SSIM=.35 objective. All seven
   auxiliary options are active: low, reflectance, illumination, Tapetum relit
   illumination, clean reflectance, clean illumination, Wiener structure. The
   fixed ordering is 18 auxiliary RGB channels + 3 base RGB + 1 HF channel.
3. Evaluate each stage separately with the current common RGB export metrics.
   Use the four-case quality table, separate parameter table and
   combined-model refinement contribution. Compare this staged experiment against the separately
   trained joint RetinexTapetum through the project's common evaluation.

Scientific changes by file: `current.py:predict` bypasses refinement entirely at
stage one; `stage_config/train` switch the trainable network set, `main` creates
a fresh deterministic refiner, `evaluate/compare` retain distinct results and
verify the upstream checkpoint SHA. The positive Tapetum architecture and
unchanged Wiener guide are imported from `current_fixed.py:make_positive` and
the verified source bundle. Pretrained native model source is RetinexNet.

```bash
python current.py --mode rgb --stage tapetum --train --test \
  --dataset DATASET --frozen NATIVE_CHECKPOINTS \
  --cache CACHE --models NEW_MODEL_ROOT --output NEW_RESULT_ROOT
# Repeat with --mode spatial --stage tapetum, then --mode both --stage tapetum.
# Only the combined Tapetum branch receives refinement:
python current.py --mode both --stage refinement --train --test \
  --dataset DATASET --frozen NATIVE_CHECKPOINTS \
  --cache CACHE --models NEW_MODEL_ROOT --output NEW_RESULT_ROOT
python compare_primary.py --output NEW_RESULT_ROOT
```

Default: 100 epochs each stage, feature width 64, refiner width 32, crop 96,
batch 16, seed 42, Tapetum LR .0001 and refinement LR .001. Explicit
`--stage tapetum` or `--stage refinement` runs just one stage (second requires
matching completed stage-one weights). Checkpoints resume only under an exact
protocol; a completed matching output is preserved. Results:
`rgb-tapetum/`, `spatial-tapetum/`, `both-tapetum/`, `both-refinement/`. Each has image outputs, CSV quality
summary, parameter count, and provenance receipts. Comparison writes
`quality.csv`, `parameters.csv`, `refinement_contribution.csv` separately.
Speed/FPS is excluded from this quality experiment; benchmark independently.
The optional older six-case diagnostic remains `current.py --compare` and must use a separate results root.
`python -m unittest test_current test_compare_primary` and `python smoke_current.py` exercise
the stage separation and isolated synthetic real train/test checkpoints.

## Optional fixed-Wiener diagnostic (not the primary 5.3 experiment)

Use `current_fixed.py` only for a separate fixed-refiner diagnostic, **not** the primary fresh staged experiment or the historical signed
Low + Structure experiment above. It accepts the current 5.1 trained
RetinexNet-3C checkpoint and current 5.2 trained 22-input-channel Wiener
checkpoint directly. The selected auxiliary inputs, width, Wiener parameters,
and exact refiner weights come from the checkpoint metadata; all seven
selected inputs are supported. It verifies the frozen source, training split,
checkpoint shard hashes and refiner source/weights before use, and only
restores native DecomNet for Tapetum. No previous test result is needed.
Current native/refinement source and evaluator are byte-exact copies in
`Current/` (see its manifest). The scientific changes are:

- `current_fixed.py:make_positive`: RGB sigmoid `T∈[0,1]` instead of historical signed
  tanh; `L_t=L*(1+D*strength*T)`. Spatial-only uses `T=1`; RGB-only uses fixed
  strength 1; both learn their corresponding branches. No illumination
  attenuation. Default feature width 64; maximum spatial strength 1.35
  (historical staged bound retained).
- `current_fixed.py:validated_checkpoint`, `FrozenDecom`: frozen DecomNet and current
  5.2 Wiener refiner are verified and never retrained; RelightNet is replaced by
  Tapetum, including the refiner's selected relit input. The refiner receives
  exactly its learned input ordering and guide settings; no hidden input
  pruning or weight conversion.
- `current_fixed.py:evaluate`: all image names are handled uniformly and the
  common exported RGB metric protocol is used. A fresh baseline evaluation
  uses the same frozen 3C+Wiener weights, and all arms use the same held-out
  dataset. The old signed model/checkpoints are not overwritten.

For every mode, substitute your actual dataset and canonical checkpoint paths.
Default crop 96, batch 16, 100 epochs, seed 42; crop/batch/seed must match 5.2.
Choose NEW results and model roots outside other checkpoints.

```bash
python current_fixed.py --mode rgb --train --test \
  --dataset DATASET --frozen NATIVE_CHECKPOINTS --refiner WIENER_CHECKPOINTS \
  --cache CACHE --models NEW_MODEL_ROOT --output NEW_RESULT_ROOT
# Repeat with --mode spatial, then --mode both.
# Evaluate the unchanged 5.2 baseline once, using the same metrics:
python current_fixed.py --mode baseline --test \
  --dataset DATASET --frozen NATIVE_CHECKPOINTS --refiner WIENER_CHECKPOINTS \
  --cache CACHE --models NEW_MODEL_ROOT --output NEW_RESULT_ROOT
python current_fixed.py --compare --output NEW_RESULT_ROOT
```

Default metrics: PSNR, SSIM, LPIPS, NIQE, BRISQUE, PI, LOE, four noise
proxies and visual maps; `--metrics` selects a common subset. Inference
timing is optional (`performance`), and should be measured separately for all
arms under identical hardware conditions. Install `pyiqa` for blind metrics.
Baseline and each variant save `Images/<key>/`, `per_image.csv`,
`summary.csv`, and `protocol.json`; the comparison checks the actual input and
frozen checkpoint identities. An existing result is never overwritten.

Validation: `python -m unittest test_current_fixed` verifies monotone positive gain,
all-seven-input auxiliary order, active gradients, and frozen refiner
parameters. `python smoke_current_fixed.py` creates a fresh isolated synthetic
dataset and real checkpoints and runs all four evaluations. CPU smoke passed
with TF 2.16.2 / PyTorch 2.2.2, including positive range, no suppression and
the common comparison. Baseline PNGs and PSNR, SSIM, LOE, enhanced-noise and
parameter counts matched the independent current 5.2 evaluator exactly.
LPIPS/NIQE/BRISQUE/PI, full-sized data and GPU are not covered by the smoke.

### Staged additive v2
Frozen DecomNet and unchanged widths/objectives. L_t=L+(1−L)⊙H⊙T; individual sigmoid outputs remain in [0,1], without λ_max. RGB-only uses H=1; spatial-only uses T=1. New isolated experiment path and intermediate visualization receipts. Historical v1 remains at its original pinned revision.
