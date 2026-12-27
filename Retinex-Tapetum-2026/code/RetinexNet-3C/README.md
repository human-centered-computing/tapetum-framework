# Retinex-3C

RetinexNet with three illumination channels; reflectance remains RGB. The original DecomNet, RelightNet and loss definitions are retained except the seven channel-required transformations.

- model.py: the author's pinned model with the old statements commented out and every changed block bracketed by START/END — Changed by Murat Delen / Murat Delen tarafından değiştirilmiştir.
- upstream_model.py: exact original source at fdc15ebc179209d17c77371a825df351a5be3ff5 (MIT; LICENSE). Git blob ad784fbd80cc1eea6cd36fe6ced4944c77fd4af0.
- workflow.py: byte-identical, actually used full 1C/3C training/testing workflow. It builds the same 3C transformation from verified upstream source; comments in the annotated model do not alter the AST. Its original SHA-256 is preserved for existing checkpoint compatibility. Run with --channels 3 for 3C; --channels 1 for the original RetinexNet.

## Reference and change map
Original author: Chen Wei and collaborators, [RetinexNet model.py at the fixed reference revision](https://github.com/weichen582/RetinexNet/blob/fdc15ebc179209d17c77371a825df351a5be3ff5/model.py). The original MIT notice is retained. The previously executed workflow is [the pinned historical source](https://github.com/human-centered-computing/tapetum-framework/blob/f6c3ee9ddd10073a7131680d0f4531f91515c967/Retinex-Tapetum-2026/source/Tests/6-RetinexNet-Full/workflow.py), SHA-256 d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890.

Every modified block in `model.py` has START, Title, Description, the commented original, the replacement, and END.

| Block / function | Before | After | Reason |
|---|---|---|---|
| DecomNet reconstruction projection | 4 channels | 6 channels | 3 reflectance + 3 illumination |
| DecomNet illumination slice | 3:4 | 3:6 | Retain native RGB illumination |
| RelightNet output convolution | 1 channel | 3 channels | Predict color-specific relighting |
| lowlight_enhance init, low illumination | concatenate scalar x3 | I_low | Already RGB |
| lowlight_enhance init, normal illumination | concatenate scalar x3 | I_high | Already RGB |
| lowlight_enhance init, relit illumination | concatenate scalar x3 | I_delta | Already RGB |
| gradient | conv2d single-channel kernel | tiled kernel + depthwise_conv2d | Original spatial gradient per RGB channel |

`workflow.py`: upstream authentication (lines 9–23), seven controlled transformations (24–46), original graph construction (47–56), training and native losses (94–138), inference and matched test (155–192), comparison (204–280). No change to source bytes, training/test split, original loss coefficients, optimizer, or checkpoint format. The annotated model is equivalent in Python AST to the seven actual transformations, not a different architecture. The original unmodified upstream source is a reference; the executable workflow uses the verified source and the exact selected channel transformation.

## Validation and operation
`RETINEX_UPSTREAM_SOURCE="$PWD/upstream_model.py" python -m unittest test_workflow` from this directory. Colab downloads the pinned workflow from this folder, verifies SHA-256, and uses the same historical model/output paths. Prior checkpoints are reused only when their provenance agrees. No new training is performed by reorganizing the source.

## Independent Colab interface (5.1.1)
The RetinexNet-3C panel uses the same 100+100 epoch, batch 16, crop 96 and author learning-rate schedule as the original RetinexNet. `colab_train.py`, `colab_ui.py` and `colab_test.py` are independently launchable, with the original-model UI at revision 4a6c48def0338c1d297a3fb5038972682bb1cadb as their control/layout reference. Only the channel count, model identity, path and preservation of RGB illumination differ. Checkpoints: `models/RetinexNet-3C/<dataset>/checkpoints/{Decom,Relight,Resume}`. Test: `Result/RetinexNet-3C/<dataset>/`; cross-dataset results separately. Resume, explicit overwrite, optional backups and independent paired/unpaired metric selection are supported. Original RetinexNet weights remain separate.

<!-- TRAINING-LOSS-STANDARD -->
## Training losses and optimization

The first seven terms train DecomNet; the last two train RelightNet. 3C preserves coefficients while using three-channel illumination and channelwise gradients; see [workflow.py](workflow.py#L24-L41). Adam uses the configured LR (default 0.001) for the first 20 epochs of each stage, then one tenth. No GAN/discriminator.

| Loss / function | Weight | Purpose | Source |
|---|---:|---|---|
| recon_loss_low | 1.0 | Reconstructs the low-light image as R × L. | [`model.py`:76](../RetinexNet/model.py#L76) |
| recon_loss_high | 1.0 | Reconstructs the normal-light image. | [`model.py`:77](../RetinexNet/model.py#L77) |
| recon_loss_mutal_low | 0.001 | Cross-reconstructs low light with normal reflectance. | [`model.py`:78](../RetinexNet/model.py#L78) |
| recon_loss_mutal_high | 0.001 | Cross-reconstructs normal light with low reflectance. | [`model.py`:79](../RetinexNet/model.py#L79) |
| equal_R_loss | 0.01 | Encourages matching reflectance of the same scene. | [`model.py`:80](../RetinexNet/model.py#L80) |
| Ismooth_loss_low | 0.1 | Edge-aware low-light illumination smoothness. | [`model.py`:83](../RetinexNet/model.py#L83) |
| Ismooth_loss_high | 0.1 | Edge-aware normal-light illumination smoothness. | [`model.py`:84](../RetinexNet/model.py#L84) |
| relight_loss | 1.0 | Matches enhanced RGB to the normal-light target. | [`model.py`:81](../RetinexNet/model.py#L81) |
| Ismooth_loss_delta | 3.0 | Edge-aware regularization of relit illumination. | [`model.py`:85](../RetinexNet/model.py#L85) |

Total losses: [`model.py`:87](../RetinexNet/model.py#L87).
