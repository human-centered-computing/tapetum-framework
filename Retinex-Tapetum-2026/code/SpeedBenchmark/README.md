# Separate inference speed benchmark

This is **not** a quality experiment or training panel. It writes only new, independent speed reports. The five canonical models retain their existing verified model sources and completed checkpoints:
RetinexNet, RetinexNet-3C, RetinexNet-Refinement, RetinexNet-3C-Refinement, RetinexTapetum.

The 20 canonical JointAblation variants are supported using the exact UI tag prefixed with `JointAblation/`: for instance `JointAblation/rgb-spatial-refinement--darkgate-on--hf-off`. Set its explicit weights directory only. Nested darkness-gate and high-frequency values are validated against the checkpoint, with inactive switches canonicalized.

The six current 5.3 variants are separately benchmarked: RGB, Spatial and Both, each as Tapetum-only and fresh Tapetum + Refinement. Staged models require the exact frozen native 3C checkpoint and completed Tapetum checkpoint; the refinement variant additionally requires the specific fresh refinement checkpoint trained with that Tapetum. The original 5.2 refiner and old diagnostic/signed 5.3 checkpoints are explicitly rejected. The adapter uses the verified current staged model, freezes DecomNet and the staged branch networks, invokes only the selected stage, and checks identity and source receipts.

## Colab

Select an A100 GPU runtime (one physical GPU); wait for other GPU training processes on that runtime to finish. Prepare project code and mount Drive using the existing notebook setup. Use the models' existing TensorFlow/TF-Keras and CUDA PyTorch dependencies. The shared benchmark does not install packages or download model code. Model folders must be present beside `SpeedBenchmark`.

Copy the example JSON and replace every path with the actual **completed checkpoint directory** (the folder containing `complete.json`). Refinement entries additionally name the exact frozen baseline checkpoint directory used during training. For the 5.3 entries, use the exact stage folder (for example rgb-tapetum__<ID> and rgb-refinement__<ID>, not their common parent). Do not specify the results folder as a weight path.

```python
# Separate Colab speed cell (set paths before running).
from pathlib import Path
import json, subprocess, sys

code = Path('/content/Retinex-Tapetum-2026/code')
config = Path('/content/speed-models.json')
# Write config from actual checkpoint paths, following example_config.json.
# config.write_text(json.dumps({...}))
out = Path('/content/drive/MyDrive/Retinex-Tapetum-2026/speed/benchmark-256')
subprocess.run([sys.executable, '-u', str(code/'SpeedBenchmark/benchmark.py'),
    '--config', str(config), '--images', '/content/Retinex-Tapetum-2026/datasets/RetinexNet-Dataset',
    '--output', str(out), '--width', '256', '--height', '256',
    '--warmup', '10', '--repeats', '10', '--device', 'cuda'], check=True)
```

All models receive the same ordered RGB test images, resized bilinearly to the same explicit width and height before timing. Batch size is always 1; use a different speed output directory for each resolution. No ground-truth images or image-quality metrics are used.

The timer covers full enhancement from preloaded float32 CPU RGB input to float32 CPU enhanced output: input transfers, required preprocessing (including CPU Wiener computation when used), decomposition, relighting/Tapetum, refinement, synchronization and final output transfers. File loading, image resizing, checkpoint loading, output PNG writing and quality computation are outside it. TF uses blocking Session.run; PyTorch CUDA calls are synchronized and output returned to the host. Each model runs in a fresh subprocess to isolate GPU allocations; the device name and UUID are verified across all runs. No concurrent or other workload should run on the GPU while measuring. The A100 check refuses CPU fallback by default; CPU mode exists only for smoke testing.

- `speed_summary.csv`: arithmetic mean and median latency in milliseconds; corresponding FPS = 1000 / latency; device, dimensions, repeats and sample count. Includes exact active inference total parameter count, training-stage trainable count, and logical parameter weight size in decimal MB (no buffers/optimizer/file overhead). Frozen parameters are included in total, but not trainable for that stage; models trained end-to-end use identical total and trainable counts.
- `speed_per_image.csv`: every timed repetition, with source image identity and SHA256.
- `speed_protocol.json`: protocol, checkpoint hashes, package versions and raw measurements.

No speed results are written to quality tables. Existing output paths are refused. Inputs and checkpoints are read only.

CPU smoke (creates and cleans temporary tiny trained checkpoints; requires TensorFlow, TF-Keras and Torch installed):
```bash
python code/SpeedBenchmark/smoke.py
python code/SpeedBenchmark/smoke_staged.py
python code/SpeedBenchmark/smoke_joint.py
```
