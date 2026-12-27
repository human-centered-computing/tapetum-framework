# 1-DecomNet

Search: independent DecomNet implementation in search_decomnet.py. Five decomposition losses; no Tapetum.

2026-12-26 — Objective variants: tapetum-five (five original terms, no enhanced smoothness), retinexnet-paper (two cross terms; reported weight 0.001 reflectance), retinexnet-code (authors' actual 0.01 reflectance and locally averaged reflectance gradients). RetinexNet-style objectives adapted to our 3-channel illumination, not identical original model. Source: https://bmvc2018.org/contents/papers/0451.pdf and https://github.com/weichen582/RetinexNet/blob/master/model.py. No real training started.

Current controlled baseline (supersedes prior objective selection): RetinexNet author-code architecture and loss coefficients, matched 1 versus 3 illumination channels; RGB projection has six rather than four outputs. Other layers 64 channels, 9×9 entry and five 3×3 ReLU convolutions. Shared trunk initialization and train/validation manifests tested. Initial candidate [{}] fixed weights; later weight search uses a reviewed shared candidate list. No Test, no trained weights reused, no real training. The prior five-term experiments remain historical, not active baseline.

Visual inference and checkpoint comparisons are in `../../Tests/1-DecomNet/`; this folder is search/training only.
