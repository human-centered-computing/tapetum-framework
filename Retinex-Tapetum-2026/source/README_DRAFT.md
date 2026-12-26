# Retinex-Tapetum 2026: scientific pipeline draft

This is an implementation draft, not a trained research result. All
comments and source documentation are English. No real data was
downloaded, transformed or trained; the old model source is unchanged.

## Modules and decisions for review

- dataset.py / dataset_names.py: standardized exact-filename paired/unpaired
  reader. Raw filename normalization has an explicit collision check;
  standardized names are never renormalized. Train and Test remain separate.
- model.py: unchanged reference baseline (positive sigmoid attention).
- model_signed.py: separate signed tanh RGB attention. Positive action
  uses the darkness gate; negative action bypasses it and may attenuate
  already-bright pixels. Negative gain is capped at complete attenuation,
  zero leaves illumination unchanged, and illumination stays within
  [0, 1+lambda_max]. The reference baseline remains unchanged. The formula
  is a hypothesis, not evidence of improved image quality. Because signed
  mode differs from baseline in more than activation, do not attribute
  performance to tanh alone without further controlled ablation.
- config.py / losses.py: the six old paired profiles were identical;
  reference values are provisional, not newly searched. Original
  Charbonnier, SSIM, color, chroma, attention, edge, dark-noise, LPIPS
  and decomposition terms retained. Attention penalty is omitted where
  the learned branch is absent. LPIPS is explicit: no silent skip when
  weight >0, no automatic package install. Review pretrained weight
  availability in Colab before research.
- train.py: deterministic file-level Train split (10%, seed 42), paired
  crop/flip/rotation, Adam, cosine schedule, validation PSNR best model,
  epoch-boundary checkpoint including settings, Train pair SHA256,
  split membership, source hashes, model/optimizer/scheduler/history.
  Default resumes the same compatible run; new run is a new directory,
  never overwrites. A fixed horizon is required on resume. CPU exact
  resume verified in the smoke test; GPU determinism not established.
  Zero workers deliberately used for readable deterministic scheduling.
  A mounted Drive may use the exclusive-lock rename fallback if hard
  links are unsupported; actual Colab/Drive behavior not yet verified.
- evaluate.py: original Test only after model selection. Raw float PSNR
  and legacy SSIM, also quantized PNG PSNR/SSIM; exact-zero MSE uses
  legacy 100 dB convention. Optional full-resolution LPIPS explicitly
  requested; otherwise marked NOT_COMPUTED. These are not yet a verified
  matched literature evaluation protocol. Unpaired inference produces
  images only, not fabricated reference metrics.
- hpo.py: only explicit reviewed candidate lists, Train validation only.
  No search range assumed and no Test access.
- ablation.py: 2x2 factorial full / no learned RGB attention / no direct
  darkness gain gate / neither. Independently initialize all four, use
  identical fixed epoch schedule (early stopping disabled for this matrix),
  same seeds and split. No RGB branch means constant positive attention
  preserving amplification; no darkness gate removes the direct gain
  multiplier but darkness cue is still a model input. This tests only
  those defined architectural effects. Separate original baseline can
  also be trained under the matched schedule.
- intervention.py / prepare_channel_dataset.py: reference-assisted RGB
  substitution, default B, exact decoded 8-bit channels and lossless PNG;
  selected channels normal, remaining low. NONE equals low, RGB equals
  normal. Original files remain untouched; manifest retains split,
  original filenames and SHA256. Generated data is explicitly rejected
  by ordinary training and benchmark code. Diagnostic ablation compares
  unprocessed hybrid, full/no-RGB trained outputs and signed RGB attention
  statistics; ground truth leakage makes it unsuitable for performance
  benchmarking or model fitting.

## Safe entry points (not run)

Run from the source directory. Paths are examples; replace with your actual
Colab directories. No command below is executed automatically.

- Configuration/readiness: python train.py --help
- Train: python train.py --dataset-root DATASET --run-dir RUN --start
- Resume: run the same command, same compatible settings and data.
- Fresh experiment: choose a new RUN directory and add --new-run.
- Test: python evaluate.py --dataset-root DATASET --run-dir RUN --output-dir NEW_RESULT --start
- HPO: python hpo.py --help (supply explicit candidate JSON before --start)
- Trained ablation plan only: python ablation.py plan --dataset-root DATASET --run-dir ROOT
- Trained ablation: python ablation.py train --dataset-root DATASET --run-dir ROOT --start
- Channel generator: python prepare_channel_dataset.py --dataset-root DATASET --output-dir NEW_DIAGNOSTIC --channels B --start
- Channel diagnostic: python ablation.py diagnostic --dataset-root DATASET --full-run FULL --no-rgb-run NO_RGB --start

Persistent automatic Drive checkpointing is achieved by choosing a Drive
run path *after* verifying the mounted filesystem and intended experiment.
No Hugging Face or GitHub publishing is implemented or started in this draft.

## Tests

python -m unittest discover -v

The test fixtures are temporary tiny synthetic images. They test exact
blue identity (12,24,136), NONE and RGB endpoints, [100,100,0] unprocessed
8-bit MAE, source file bytes, collision rejection, signed attenuation,
architecture construction, epoch resume identical to uninterrupted CPU
run, original Test output and diagnostic separation. These are code tests,
not scientific evidence. Real multi-dataset training, HPO, LPIPS, CUDA,
Colab/Drive and fair literature comparisons are not verified. The local
Torch 2.2.2 warns about NumPy 2.x ABI; tested paths avoid NumPy conversion.
