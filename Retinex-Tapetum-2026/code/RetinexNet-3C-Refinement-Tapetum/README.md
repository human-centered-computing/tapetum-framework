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
