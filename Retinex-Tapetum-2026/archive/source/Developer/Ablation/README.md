# Ablation
The independent Colab section 7.3 selects a Developer NPY dataset, fixed DecomNet
and auxiliary cache, then four switches: RGB attention, learned darkness/spatial
amplification, the single auxiliary signals line (D and HF), and learned
reconstruction refinement. DecomNet remains fixed. Disabled concatenated signals
are zero, disabled multiplication gates are one, disabled enhancement branches
together are identity. The learned spatial branch alone can be replaced by a
documented constant so RGB attention can be isolated.
Use `ablation.py --help` for all options. Single fixed-weight inference tests
and explicitly selected matrix tests use the same input weights and frozen
cache. Train Tapetum and train reconstruction are separate actions; disabled
branches and switches are recorded in checkpoint metadata. A matrix of inference
switches is not a matrix of independently retrained models.
