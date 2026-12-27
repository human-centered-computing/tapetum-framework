# RetinexNet — original one-channel reference

The Colab 4.1 launcher uses the byte-verified original author TensorFlow graph of [Wei et al.](https://github.com/weichen582/RetinexNet) through our pinned `Retinex-3C/workflow.py` (1C mode, immutable commit 45cf011c3b3f0542cee3b44e76e22eb3638c8e7a). The original arch and two-stage source training are unchanged. See [paper](https://arxiv.org/abs/1808.04560) §4.1 for batch 16 and crop 96; epochs 100 each and 0.001 for epochs 1–20 then 0.0001 come from author code. This launcher does not implement the paper's separately described end-to-end fine tuning.

Changed by Murat Delen: `colab_41.py` replaces manual experiment naming with a canonical model/dataset path, explicit overwrite and dated backup options, and a hyperparameter receipt taken from the completed protocol. The current record is promoted only after staged completion. Test and train are independent; author published weights and our retrained results are not conflated. Hyperparameter search and best search checkpoints are separate activities; this launcher does not claim to perform a search.

Models: `models/5/RetinexNet/<dataset>/checkpoints/latest/RetinexNet-1C`; trained results: `Result/RetinexNet/<dataset>/RetinexNet-1C`. Existing records remain until explicitly replaced.
