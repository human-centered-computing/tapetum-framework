# Retinex-Tapetum Developer — experimental workspace

Four independently executable stages. Existing Search and Tests code, datasets and
trained weights remain untouched. The developer is intended for controlled
research, not yet a benchmark or a claim of improved image quality.

| Stage | Frozen input | Float32 output | Trainable |
|---|---|---|---|
| 1-DecomNet | Explicit 3C checkpoint and input RGB | low, R, L, R×L | separate DecomNet trainer |
| 2-Auxiliary-Signals | exact stage 1 manifest | HF, D, L_HF | no (deterministic) |
| 3-Tapetum-Module | exact stage 1 and 2 manifests | T, strength, Lambda, L_t, I_base | RGB attention and dark spatial strength; stage-specific weights |
| 4-Reconstruction-and-Refinement | exact stage 1/2/3 manifests | base, residual, raw, enhanced | separate refinement trainer |

Every stage writes native NCHW **float32 NPY** without clipping, plus preview PNGs.
Signed/positive maps use visualization-only scaling; see manifest for actual ranges.
Never feed PNG to another stage. SHA-256 checked tensor files and dependency manifests
prevent accidental comparisons across different frozen data. Artifacts are never
silently overwritten; choose a new run/candidate when changing settings.
A fixed DecomNet/Signals run can serve many Tapetum and reconstruction candidates.

## Developer Dataset Manager

27 source records, isolated acquisition, original byte-copy or explicit paired Normal RGB channel replacement (PNG + uint8 NPY). Reference-assisted variants can be selected for explicitly requested diagnostic training and tests; their outputs are labelled diagnostic and cannot be reported as the original low-light benchmark.

## Local and Colab
Use the 7. Developer section of the existing Retinex-Tapetum Colab notebook (dynamic form parameters).
Root must be a complete checkout/copy of this source tree, not only Developer. Colab section 1 acquires GitHub source; Developer (section 7) reads the existing Colab source/Developer tree directly. No ZIP dependency or duplicate source download. Public catalog excludes unverified share links and archive passwords; use an authorized dataset source or the already prepared original dataset.
Python environment: PyTorch and NumPy versions with matching ABI, Pillow; TensorFlow
for native TF checkpoint reading; optional pyiqa for separately requested LPIPS,
DISTS, NIQE, BRISQUE, PIQE (availability depends on installed provider/weights).
GPU on Colab is optional; choose device explicitly. No dependency installs or
training at notebook import. Checkpoint selection must be explicit.

Example, from Developer, using actual paths:
```sh
python developer.py decomnet --dataset LOL-v1 --dataset-root /data/LOL-v1 --split Test --run r01 --backend tf3c --checkpoint /models/RetinexNet-3C/LOL-v1/Decom/model-prefix
python developer.py signals --dataset LOL-v1 --dataset-root /data/LOL-v1 --split Test --run r01
python developer.py tapetum --dataset LOL-v1 --dataset-root /data/LOL-v1 --split Test --run r01 --candidate baseline --checkpoint /models/Tapetum/best.pt --variant baseline --base 128 --lambda-max 1.35
python developer.py reconstruction --dataset LOL-v1 --dataset-root /data/LOL-v1 --split Test --run r01 --candidate baseline
# Run a new tapetum candidate and reconstruction, then compare:
python developer.py compare --dataset LOL-v1 --dataset-root /data/LOL-v1 --split Test --run r01 --baseline baseline --candidate candidate
```
Use `--unpaired` for datasets without normal targets, `--limit` for a fixed sample
subset. A reconstruction candidate can reuse another candidate's exact Tapetum
manifest with `--tapetum-candidate baseline`. `--no-rgb` and `--no-dark`
are inference ablations, not trained ablations. For a trained variant explicitly
choose the corresponding architecture and checkpoint. TF checkpoint adapter
strictly maps the RetinexNet-3C convolution kernels to the existing PyTorch
architecture; it needs a real TF parity check before claiming numeric equality.

## Independent training
Stage 1 uses the existing controlled RetinexNet-3C DecomNet trainer:
`python 1-DecomNet/train_decomnet.py --dataset LOL-v1 --dataset-root /data/LOL-v1 --experiment d01 --start`.
For stages 3/4 first cache the Train split via `developer.py decomnet` and
`developer.py signals`. For stage 4 run the desired Tapetum candidate first.
`python 3-Tapetum-Module/train_tapetum.py --dataset LOL-v1 --dataset-root /data/LOL-v1 --input-run train01 --experiment t01 --epochs 120 --crop 256 --base 128`
and analogous `4-Reconstruction-and-Refinement/train_reconstruction.py` with
`--tapetum-candidate baseline`. Each trains only its own component on frozen
Train tensors, holds out deterministic Train validation, writes best/last and
history under that module's `models/<dataset>/<experiment>/`; no Test training.
Stage 2 has no weights. Choose experiment names separately for every new run.
The initial stage 3/4 loss is raw RGB L1 (provisional), not the old end-to-end
training loss. Existing models can initialize experiments only with strict shape
and architecture compatibility. No random weights used for inference silently.

## Comparison
`outputs/<dataset>/<split>/<run>/Comparison/<baseline>__vs__<candidate>/`
contains per-image CSV, mean CSV, candidate-minus-baseline delta CSV and
side-by-side contact sheets. Reference PSNR and SSIM, per-channel RGB PSNR and
MAE apply only to aligned image targets: R×L compares to the input, enhanced
and I_base compare to normal. Intermediate maps get descriptive float statistics
(luminance, entropy, gradient, colorfulness, raw min/max, clipping fraction),
not invented reference scores. Optional `--iqa lpips niqe brisque piqe dists`
explicitly requests those metrics; unavailable metrics are recorded as not
computed. Some metric packages may require separate pretrained weight downloads.
No-reference descriptors alone are not proof of perceptual improvement.

Run: `python test_developer.py`. Tests use synthetic tensors/images and isolated
temporary models, not real data. No real training or research performance
claimed by these tests. Use an untouched Test split for final results.

### Training-time and inference-time ablation controls
For Tapetum, `--no-rgb` replaces RGB attention with ones, `--no-dark` removes
the multiplicative darkness gate (factor one), `--no-d-signal` replaces the
concatenated darkness feature with zeros and makes the gate neutral, and
`--no-spatial` freezes/bypasses the learned spatial branch with explicit
`--fixed-spatial-gain` (default one). Both RGB and spatial disabled give identity
illumination, not an accidental brightness boost. Disabled trainable branches
receive no gradients. For reconstruction `--no-hf-signal` substitutes zeros,
and `--detail-source HF|L_HF` selects the fixed input; SIS requires HF.
These options apply in the independent trainers and inference. Training masks
are written to both checkpoint and manifest. Inference with a different mask
requires explicit `--allow-counterfactual`, and is labelled as such.
