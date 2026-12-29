# Retinex-Tapetum-Basic-Attention

**Current comparison contract (T22):** direct reflectance removed from RGB attention, which receives low RGB (3), illumination RGB (3), darkness (1), RGB-derived features (15): 22→64→64→3. T25/HF26 descriptions below refer to historical releases. Spatial amplification and shared Refinement are unchanged.

DecomNet + RGB Attention only. D remains an input cue. L_t=clip(L+T,0,1); no learned or analytic spatial multiplication. No Refinement. Independent official Train/Test, 100 epochs, LR .001 then .0001 after 20. Only selected learned modules exist.
