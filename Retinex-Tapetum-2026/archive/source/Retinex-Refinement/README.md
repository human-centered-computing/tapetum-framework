# Retinex-Refinement

Separate RGB reconstruction refinement, input base RGB + one signed high-frequency map; no Tapetum. The original RetinexNet did not contain this refinement block.

- colab_workflow.py: exact former 5.2.1 executable code below its Colab form (both RetinexNet and RetinexNet-3C). The caller supplies DATASET, RUN_TRAIN, RUN_TEST, SAVE_TO_DRIVE, VISUAL_COMPARISON, CALCULATE_PSNR, CALCULATE_SSIM, CALCULATE_LPIPS, OUTPUT_ROOT, DRIVE_OUTPUT_ROOT.
- colab_workflow_annotated.py: semantically identical addition, START/END annotation.
- refinement.py, workflow.py, test_refinement.py: isolated original source and tests; expected shared model.py under source.
Existing dataset/cache/checkpoint paths and targets are unchanged; the code extraction is not a new training or metric result.

## Reference and changes
The original [RetinexNet author model](https://github.com/weichen582/RetinexNet/blob/fdc15ebc179209d17c77371a825df351a5be3ff5/model.py) does not include a residual refinement head. This is an added independent experiment. The immediate source is the existing Retinex-Tapetum `source/model.py` ColorRefinement module and the former Colab 5.2.1 implementation. The historical form's executable body, extracted without replacing any logic, is `colab_workflow.py` (SHA-256 3ebb9fbc6032936d59ee3cb6e44a8699fa50fc1eb31d3a59616338a00440fa48).

| Location in executable code | Change / reason |
|---|---|
| 5–18: luminance and signed HF | Derive a single signed structural signal, not a visual magnitude image. |
| 19–98: original residual head blocks | Retain the depthwise, residual and gate architecture; scale residual by 0.08. |
| 105–136: Refinement | Change the previous full Tapetum head's 13-channel input to RGB reconstruction (3) + signed HF (1). Remove RGB attention/Tapetum and spatial gain inputs. |
| 190–221: RefinementPairs | Match reconstruction, illumination and Low reference; validate the saved signed HF. |
| 239–289: training/test | Train refinement alone; use independent checkpoint, held-out test, and Low reconstruction target. |
| 290 onward: comparison | Matched PSNR/SSIM/LPIPS and visual reporting. |
| 383–426: frozen decomposition and safe copy | Reuse or compute frozen training R/L, verify saved files; no learned DecomNet update. |

In `colab_workflow_annotated.py`, START/END enclose the added module and explicit old 13-channel head/concatenation statements; Title and Description explain why. Original RetinexNet has no corresponding refinement block to comment out. The historical executable is unmodified. The Colab form passes its selected variables to the extracted GitHub source rather than embedding the 26 KB executable. Keep the prior Low target separate from Normal enhancement.
