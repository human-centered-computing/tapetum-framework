# Colab experiment launchers (sections 5.1–5.3)

These are local replacement cells for the current research notebook, identified by the original cell IDs in `manifest.json`. The loaders call source files from the immutable GitHub revision [45cf011c3b3f0542cee3b44e76e22eb3638c8e7a](https://github.com/human-centered-computing/tapetum-framework/tree/45cf011c3b3f0542cee3b44e76e22eb3638c8e7a/Retinex-Tapetum-2026/source). Each downloaded executable and dependency is SHA256-verified. Existing Colab form choices and historical experiment locations are retained; 5.3 alone has a distinctly named new experiment and reduced learning rate.

| Cell | Workflow |
|---|---|
| 5.1.1 | Original RetinexNet 1C (complete natural 3-channel reflectance and 1-channel illumination) |
| 5.1.2 | RetinexNet 3C, channel-only change |
| 5.1.3 | Compare existing 1C/3C test results |
| 5.2.1 | Historical low-target residual refinement, both branches (exact legacy executable) |
| 5.2.2 | 3C Wiener-HF residual, selectable inputs and losses |
| 5.3.1–3 | Independent RGB, Spatial, and RGB+Spatial Tapetum variants; frozen DecomNet/refiner |
| 5.3.4 | Four-model comparison using stored results only |

5.3 uses `5.3-tapetum-swap-v2` by default, the revised 0.0001 learning rate, and a separate checkpoint location `models/5/<model>/<dataset>/checkpoints/<experiment>`. Its frozen prerequisite weights, baseline outputs, and full-image decomposition cache retain the original historical paths. The three cases share a result root `tests/5.3-Tapetum-Swap/<dataset>/<experiment>` and the comparison verifies provenance. Existing v1 data are not modified; the launcher rejects the v1 experiment name.

The old 5.1 test adapter for TensorFlow physical-device metadata compatibility is retained unchanged; it does not change numerical computation or stored source. The exact archived 5.2.1 body is loaded with the ten original form values. Its legacy frozen-DecomNet inference still requires the old research-source directories for the 1C/3C image-I/O adapters (reference 9440565e) and old checkpoints/test outputs; if missing, it fails explicitly rather than reconstructing a possibly different model. This is an unresolved fresh-Colab dependency of that historical experiment.

Validation: all nine Python cells compiled; all original form parameters were matched against the actual notebook snapshot (only 5.3 new experiment name and learning rate differ); all four 5.3 loaders verified local bytes against the pinned SHA256 manifest and passed temporary, mocked-process execution/argument routing. No live Colab writes, GPU run, result regeneration, or training were performed.
