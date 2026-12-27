# Checkpoint directory structure

The four dataset paths are LOL-v1, LOL-v2/Real_captured, LOL-v2/Synthetic and UHD-LL down4. For all eight comparison models and six experimental variants, Drive mirrors `models/5/<model>/<dataset>/checkpoints/<run>/`. Separate published weights and custom experiment runs; retain Decom, Relight, refinement and resume subdirectories when the model uses them. Record source commit, weight hashes, dataset split, settings and completion evidence. Do not overwrite existing or partial runs. Binary checkpoints and private data are not published here.

The names KinD_plus and URetinex-Net-PLUS preserve the existing project path names for KinD++ and URetinex-Net++. RetinexTapetum is the proposed model. Empty tracked directories are represented by documentation only.
