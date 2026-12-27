# Retinex-3C-Refinement-Tapetum-Common

Shared immutable, explicitly referenced implementation for the three independent RGB, Spatial and RGB-Spatial experiment entry points. They do not consume each other's trained weights. Reference: [Retinex-3C-Refinement](../Retinex-3C-Refinement/README.md). Previous historical 5.3.1–3 runtime `swap_previous.py` preserved exactly, SHA-256 9e4b4a960a607d664cef2cd9dad9ca623a1957ec00593b9c1fa81cd0c7094b63.

## Changes from previous run
`swap_stable.py`:
- `predict`: previously the training losses received the clipped final enhanced tensor, now the raw residual sum before final clipping. Inference still uses the original clipped output; base clipping and 5.2 refiner input ordering are unchanged.
- `train`: retain missing/nonfinite/zero gradient stopper, report RGB attention saturation and output outside [0,1] when zero-gradient occurs, clip global norm to 1.0 and report it in the log.
- `main`: Adam initial rate changed from .001 to .0001 in a new protocol. Identical for each of the three runs; previous record not reused for new training. The previous real run failed at first epoch after batch 25 due to zero gradient; the exact contribution of clipping or saturation was not measured. The changes are a controlled candidate, not a demonstrated fix on the real dataset.
- `launcher.py`: verified source mapping into a separate legacy-shaped runtime, explicit immutable file hashes, refuses mismatched existing files. Existing baseline checkpoints, dataset and result paths remain independently selectable. The three wrappers force distinct modes.
- `comparison.py`: dedicated read-only comparison of completed same-dataset, same-provenance results, excluding incomparable timing measures.

Every direct change is bracketed by START/END — Changed by Murat Delen, Title and Description (with previous lines retained as comments in the modified block). The frozen source and loss definitions are unmodified. A synthetic regression tests a final output clipping case, separate active gradients and frozen refiner weights. Run `python -m unittest test_stable` in this folder. Real training and test are still required.
