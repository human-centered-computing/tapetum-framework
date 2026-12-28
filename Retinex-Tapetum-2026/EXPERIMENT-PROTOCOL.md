# Retinex-Tapetum comparison protocol

Eight current models: RetinexNet, RetinexNet-3C-Basic, RetinexNet-Refinement, RetinexNet-3C, Retinex-Tapetum-Basic, Retinex-Tapetum, Retinex-Tapetum-Basic-Sequence, Retinex-Tapetum-Sequence.

- Datasets: LOL-v1, LOL-v2 Real Captured, LOL-v2 Synthetic, UHD-LL down4.
- Baseline study: 100 epochs per trainable stage; same fixed train/validation/test partitions within each dataset; current documented defaults, no Optuna. Log actual hours, device, active parameters, train budget per stage, checkpoint selection rule; uniform metric definitions. Where architectures have different phase schedules, disclose these rather than claiming equal compute.
- Keep test data strictly out of training and hyperparameter selection.
- Second study: only final Retinex-Tapetum, independent Optuna validation selection for each dataset; equal disclosed trial budget. Retrain using selected config for 100 epochs; consider 200 only after separate validation decision.
- Checkpoints always persist in Drive; output image/visual transfer is optional and defaults on. Reset backs up existing weights before fresh training; normal start resumes matching incomplete protocol. Previous experiments remain in dated backup.

**Controlled split:** sorted official Train pairs shuffled with fixed split seed 42, first round(10%) held out, remaining pairs fit. Official Test set is never used for fitting or checkpoint choice (LOL-v1: 437 fit, 48 validation, 15 test). Legacy stages use minimum native phase validation loss over fixed held-out patches; Tapetum variants use their validation objectives. Stage counts and objective differences must be reported. Historical refinement-off Sequence run is Basic-Sequence, not final Sequence.
