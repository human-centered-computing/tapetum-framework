# Retinex-3C-Refinement-Tapetum-RGB-Spatial

Reference: [Retinex-3C-Refinement](../Retinex-3C-Refinement/README.md), using its exact trained native 3C DecomNet and Wiener residual checkpoints. The historical [RetinexNet author source](https://github.com/weichen582/RetinexNet/blob/fdc15ebc179209d17c77371a825df351a5be3ff5/model.py) and [5.2 experiment code](https://github.com/human-centered-computing/tapetum-framework/tree/046ef6b1d94f39b7ea3537f1614b78d5afb9d3d8/Retinex-Tapetum-2026/source/Tests/5-RetinexNet-3C-Detail) are fixed references.

## Change
- Title: Joint RGB and spatial experiment
- Description: Replace RelightNet with both signed RGB attention and darkness-gated spatial amplification. Train both independent Tapetum branches together from fresh initial weights.
- Previous baseline: native DecomNet → RelightNet → RGB reconstruction → Wiener refinement.
- New pathway: frozen native DecomNet → Tapetum RGB-Spatial → RGB reconstruction → frozen exact Wiener refinement. Only this experiment's active Tapetum parameters learn. No other Tapetum run is a prerequisite.
- `workflow.py` fixes the mode to `both` using the [common verified launcher](../Retinex-3C-Refinement-Tapetum-Common/launcher.py). The [common engine](../Retinex-3C-Refinement-Tapetum-Common/swap_stable.py) contains the old/new and START/END, Title and Description blocks; its previous source is preserved independently. This run reads the same pinned Train/Validation/Test pairs and fixed checkpoints, writes separate mode-specific weights and test results, and rejects incompatible provenance.

## Training correction
The previous RGB session stopped in epoch 1 after a zero gradient was detected. This new protocol preserves the zero-gradient guard and adds saturation diagnosis, uses training loss on the pre-clamp residual sum (final test output still clamped), clips gradient norms to 1.0, sets Adam initial learning rate to 0.0001 for all cases, and preserves approved loss terms and weights. Use a new experiment ID; never silently resume old weights under the revised protocol. No new empirical result is claimed.
