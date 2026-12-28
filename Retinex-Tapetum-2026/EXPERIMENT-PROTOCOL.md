# Retinex-Tapetum comparison protocol

Eight current models: RetinexNet, RetinexNet-3C-Basic, RetinexNet-Refinement, RetinexNet-3C, Retinex-Tapetum-Basic, Retinex-Tapetum, Retinex-Tapetum-Basic-Sequence, Retinex-Tapetum-Sequence.

- Datasets: LOL-v1, LOL-v2 Real Captured, LOL-v2 Synthetic, UHD-LL down4.
- Baseline study: 100 epochs per trainable stage; same source Train and Test pairs within each dataset (training and validation partitions are not yet identical across architectures); current documented defaults, no Optuna. Log actual hours, device, active parameters, train budget per stage, checkpoint selection rule; uniform metric definitions. Where architectures have different phase schedules, disclose these rather than claiming equal compute.
- Keep test data strictly out of training and hyperparameter selection.
- Second study: only final Retinex-Tapetum, independent Optuna validation selection for each dataset; equal disclosed trial budget. Retrain using selected config for 100 epochs; consider 200 only after separate validation decision.
- Checkpoints always persist in Drive; output image/visual transfer is optional and defaults on. Reset backs up existing weights before fresh training; normal start resumes matching incomplete protocol. Previous experiments remain in dated backup.

**Preflight limitation:** original RetinexNet and 3C Basic currently train on all official Train pairs and retain terminal checkpoints; Tapetum variants hold out validation data and select by validation loss (LOL-v1: 485 versus 437 fitting pairs). Do not describe these defaults as an identical partition or checkpoint-selection protocol. Either report this as a default-protocol comparison or agree a shared validation split and checkpoint-selection rule before the controlled study. The historical refinement-off Sequence run is Basic-Sequence, not final Sequence.
