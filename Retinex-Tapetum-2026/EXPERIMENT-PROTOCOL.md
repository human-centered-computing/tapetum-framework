# Retinex-Tapetum comparison protocol

Nine current models: RetinexNet, RetinexNet-3C-Basic, RetinexNet-Refinement, RetinexNet-3C, Retinex-Tapetum-Basic, Retinex-Tapetum, Retinex-Tapetum-Basic-Sequence, Retinex-Tapetum-Sequence, Retinex-Tapetum-Basic-0-1.

- Datasets: LOL-v1, LOL-v2 Real Captured, LOL-v2 Synthetic, UHD-LL down4.
- Baseline study: 100 epochs per trainable stage; same official Train and Test partitions within each dataset, no held-out validation during the fixed-epoch comparison; current documented defaults, no Optuna. Log actual hours, device, active parameters, train budget per stage, terminal stage checkpoint; uniform metric definitions. Where architectures have different phase schedules, disclose these rather than claiming equal compute.
- Keep test data strictly out of training and hyperparameter selection.
- Second study: only final Retinex-Tapetum, independent Optuna validation selection for each dataset; equal disclosed trial budget. Retrain using selected config for 100 epochs; consider 200 only after a separate decision based on training diagnostics, never iterative test selection.
- Checkpoints always persist in Drive; output image/visual transfer is optional and defaults on. Reset backs up existing weights before fresh training; normal start resumes matching incomplete protocol. Previous experiments remain in dated backup.

**Official split:** Every official Train pair is part of the training pool; every official Test pair is used for final evaluation only. No Train holdout in the fixed 100-epoch comparison. LOL-v1: 485 Train, 15 Test. Terminal checkpoints are selected by the predetermined phase epoch count, not test scores or a held-out validation loss. Historical refinement-off Sequence is Basic-Sequence, not final Sequence.

**Optuna only:** use a temporary Train-only validation split to tune final Retinex-Tapetum, never the official Test. Then retrain using all official Train pairs and selected settings; after completing the fixed epochs, evaluate the official Test once.

Optuna combined mode uses three objectives per stage (SSIM, LPIPS, PSNR with prior-metric guardrails), default 12 trials per objective and 100 epochs per trial. It first searches Base, then creates a search-only Base checkpoint from the inner Train fit subset before Refinement search. Do not reuse full-Train benchmark Base weights for search validation. The final selected dataset config is saved only once the combined search finishes; final benchmark training remains a separate full-official-Train run.

Configuration layout: each model has four explicit baseline-not-optimized dataset profiles under `code/<model>/config/config-<dataset>.py`. Final Retinex-Tapetum uses `code/Retinex-Tapetum/optimization.py` to invoke the Train-only HPO implementation. After successful search, only selected configuration values are written into the model-specific code/config path (Colab and Drive). Experiment receipts/SQLite stay in optuna/, trained weight files in models or search-only experiment output, and visual/test results in results/. No trial data or checkpoints are stored in code.

Controlled spatial range ablation: compare Basic H in [-1,1] with Basic-0-1 H in [0,1] on all four official splits, without Refinement, identical initial H, architecture topology, seed, optimizer, epochs and loss weights. Nonnegative H target restricted to feasible range; independent checkpoints/config/results. 36 baseline runs. Compare PSNR/SSIM/LPIPS and same-mask enhanced noise; confirm paired flat-region noise and edge preservation with fixed masks and paired reference after both runs. No Optuna for this ablation.
