# Retinex-Tapetum-Basic-0-1

**Current comparison contract (T22):** direct reflectance removed from RGB attention, which receives low RGB (3), illumination RGB (3), darkness (1), RGB-derived features (15): 22→64→64→3. T25/HF26 descriptions below refer to historical releases. Spatial amplification and shared Refinement are unchanged.

Controlled ablation of Retinex-Tapetum-Basic. No Refinement. Only the spatial family changes: H = sigmoid(z) in [0,1], Lambda = H*(1-max_RGB(L)), L_t = L+T*Lambda. The detached spatial supervision target is constrained to [0,1]. Initial illumination matches signed H=tanh(1); parameter counts, topology, other losses, training defaults and dataset profiles are identical. Checkpoints and results are independent. Train on all official Train pairs, evaluate official Test only after training. Compare noise, PSNR, SSIM, LPIPS and detail preservation on the same image pairs. Four separate 100-epoch baseline runs. No Optuna.
