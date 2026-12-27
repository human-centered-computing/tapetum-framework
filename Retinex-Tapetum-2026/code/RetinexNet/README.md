# Original RetinexNet sources (unchanged)
Source: https://github.com/weichen582/RetinexNet/tree/fdc15ebc179209d17c77371a825df351a5be3ff5

- main.py: author training/test entry point
- model.py: author model definitions and training routines
- utils.py: author image and augmentation helper functions

These files are preserved byte-for-byte for comparison, not used as the project 3C launcher. See [3C model.py](../RetinexNet-3C/model.py) and [workflow.py](../RetinexNet-3C/workflow.py). The original MIT license is retained.

The original model.py is the canonical verified model source for the RetinexNet 4.1 Colab training and testing panel.

<!-- TRAINING-LOSS-STANDARD -->
## Training losses and optimization

The first seven terms train DecomNet; the last two train RelightNet. Original single-channel illumination is retained. Adam uses the configured LR (default 0.001) for the first 20 epochs of each stage, then one tenth. No GAN/discriminator.

| Loss / function | Weight | Purpose | Source |
|---|---:|---|---|
| recon_loss_low | 1.0 | Reconstructs the low-light image as R × L. | [`model.py`:76](model.py#L76) |
| recon_loss_high | 1.0 | Reconstructs the normal-light image. | [`model.py`:77](model.py#L77) |
| recon_loss_mutal_low | 0.001 | Cross-reconstructs low light with normal reflectance. | [`model.py`:78](model.py#L78) |
| recon_loss_mutal_high | 0.001 | Cross-reconstructs normal light with low reflectance. | [`model.py`:79](model.py#L79) |
| equal_R_loss | 0.01 | Encourages matching reflectance of the same scene. | [`model.py`:80](model.py#L80) |
| Ismooth_loss_low | 0.1 | Edge-aware low-light illumination smoothness. | [`model.py`:83](model.py#L83) |
| Ismooth_loss_high | 0.1 | Edge-aware normal-light illumination smoothness. | [`model.py`:84](model.py#L84) |
| relight_loss | 1.0 | Matches enhanced RGB to the normal-light target. | [`model.py`:81](model.py#L81) |
| Ismooth_loss_delta | 3.0 | Edge-aware regularization of relit illumination. | [`model.py`:85](model.py#L85) |

Total losses: [`model.py`:87](model.py#L87).
