# Model reference cards and published results

Original-paper results, author-repository results and independent comparator rows carry distinct provenance. The pinned revisions are verified author release snapshots, not necessarily historical training commits. Checkpoint bytes and runtime compatibility need separate verification. These are not remeasured project results.

## RetinexNet

- Paper: [Deep Retinex Decomposition for Low-Light Enhancement](https://arxiv.org/abs/1808.04560), BMVC 2018.
- Source: [Author implementation](https://github.com/weichen582/RetinexNet) • [fdc15ebc179209d17c77371a825df351a5be3ff5](https://github.com/weichen582/RetinexNet/tree/fdc15ebc179209d17c77371a825df351a5be3ff5).
- Weights: [author_repository](https://github.com/weichen582/RetinexNet/tree/fdc15ebc179209d17c77371a825df351a5be3ff5/model)
- Architecture: TensorFlow decomposition into RGB reflectance and single-channel illumination; subsequent multiscale illumination adjustment reconstructs output. Paper also describes optional illumination-aware BM3D denoising; distinguish paper from released native code.
- Settings: [Source](https://github.com/weichen582/RetinexNet#training-usage)

The original BMVC paper §4 reports visual comparisons, not directly tabulated PSNR/SSIM/LPIPS scores. Later independent papers provide numerical competitor results; do not misattribute them to Wei et al.

The author README release recipe differs from the paper recipe; record both. Our 3C modification is a different model, not the published RetinexNet.

<details>
<summary>Published benchmark results</summary>

| Dataset | Metrics | Source and protocol |
|---|---|---|
| LOL-v1 | PSNR=16.77, SSIM=0.56 | [independent_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| LOL-v2 / Real_captured | PSNR=15.47, SSIM=0.567 | [independent_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| LOL-v2 / Synthetic | PSNR=17.13, SSIM=0.798 | [independent_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| SID | PSNR=16.48, SSIM=0.578 | [independent_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| SMID | PSNR=22.83, SSIM=0.684 | [independent_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| SDSD indoor | PSNR=20.84, SSIM=0.617 | [independent_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| SDSD outdoor | PSNR=20.96, SSIM=0.629 | [independent_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| LOL-v1 | PSNR=16.774, SSIM=0.5594, LOE=1712.6, LOE_ref=2084.8, NIQE=9.7289, DeltaE=15.8936 | [independent_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV author's LOL protocol, Table 1. Competitor RetinexNet evaluated by KinD++ authors; paper 460 real and 240 synthetic training pairs. NIQE uses the authors' retrained natural-image statistics. |
| LIME excluding #6 | NIQE=3.7644 | [independent_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| LIME #6 only | NIQE=15.1991 | [independent_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| NPE | NIQE=4.0676 | [independent_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| MEF | NIQE=5.0047 | [independent_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| DICM | NIQE=4.712 | [independent_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| LOL (100 test pairs, RUAS protocol) | PSNR=13.096, SSIM=0.429, LPIPS=0.864 | [independent_paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Liu_Retinex-Inspired_Unrolling_With_Cooperative_Prior_Architecture_Search_for_Low-Light_Image_CVPR_2021_paper.pdf): RUAS CVPR Table 1, paper states 689 training/search pairs and 100 sampled test pairs for LOL, not eval15. MIT test uses 100 pairs and 500 low-light training images. |
| SICE Part2 | PSNR=15.99, SSIM=0.53, MAE=104.81 | [independent_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 2, SICE Part2 subset; PSNR/SSIM plus MAE on authors' scale, not necessarily same aggregation as this project's MAE. |
| NPE | US=3.3, PI=3.18 | [independent_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| LIME | US=2.32, PI=3.08 | [independent_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| MEF | US=2.8, PI=2.86 | [independent_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| DICM | US=2.88, PI=3.24 | [independent_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| VV | US=1.96, PI=2.95 | [independent_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| All 202 images (authors' average) | US=2.58, PI=3.06 | [independent_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |

</details>

## KinD++

- Paper: [Beyond Brightening Low-light Images](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf), IJCV 2021.
- Source: [Author implementation](https://github.com/zhangyhuaee/KinD_plus) • [6e50ecdbf092420276bf4cf18f7343110b20e17f](https://github.com/zhangyhuaee/KinD_plus/tree/6e50ecdbf092420276bf4cf18f7343110b20e17f).
- Weights: [author_download](https://drive.google.com/file/d/1RuW6fgkDEQ6v9GMlcWgtWiGglew6jplO/view)
- Architecture: Retinex decomposition, reflectance restoration using multi-scale illumination attention (MSIA), and controllable illumination adjustment. This is KinD++, not the earlier KinD.
- Settings: [Source](https://github.com/zhangyhuaee/KinD_plus/blob/master/evaluate_LOLdataset.py)

Paper and repository training-set descriptions differ. The released paired LOL script derives exposure and reflectance ratios using the high image. Do not use target assistance in the custom input-only protocol; choose a fixed ratio from validation, not test.

Paper's NIQE feature distribution is adapted using 100 extra PIRM natural images; do not equate these NIQE values with another implementation.

Input-referenced LOE rewards no enhancement (zero error). LOE_ref uses the normal-light target and can only be computed on paired datasets.

<details>
<summary>Published benchmark results</summary>

| Dataset | Metrics | Source and protocol |
|---|---|---|
| LOL | PSNR=21.3003, SSIM=0.8226, LOE=849.6, LOE_ref=776.2, NIQE=3.8807, DeltaE=8.7425 | [own_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV author's LOL protocol, Table 1. Paired target-assisted adjustment in released evaluation_LOLdataset.py; paper 460 real and 240 synthetic training pairs. NIQE uses the authors' retrained natural-image statistics. |
| LIME excluding #6 | NIQE=2.9807 | [own_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| LIME #6 only | NIQE=9.4144 | [own_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| NPE | NIQE=3.1466 | [own_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| MEF | NIQE=3.2116 | [own_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| DICM | NIQE=2.8768 | [own_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| MIT-Adobe FiveK (original KinD++ weights) | PSNR=20.4966, SSIM=0.7357, LOE=659.2, LOE_ref=747.6, NIQE=3.7934, DeltaE=10.131 | [own_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): Table 4, non-retrained KinD++. Authors' protocol; do not combine with the retrained row. |
| MIT-Adobe FiveK (retrained) | PSNR=21.9916, SSIM=0.801, LOE=562.3, LOE_ref=641.2, NIQE=3.5117, DeltaE=8.6326 | [own_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): Table 4, KinD++(R), retrained on FiveK. |

</details>

## URetinex-Net++

- Paper: [Interpretable Optimization-Inspired Unfolding Network for Low-Light Image Enhancement](https://doi.org/10.1109/TPAMI.2024.3524538), IEEE TPAMI 2025.
- Source: [Author implementation](https://github.com/AndersonYong/URetinex-Net-PLUS) • [94926c252a1d077504b12160ef7fb66ea1c10476](https://github.com/AndersonYong/URetinex-Net-PLUS/tree/94926c252a1d077504b12160ef7fb66ea1c10476).
- Weights: [author_repository](https://github.com/AndersonYong/URetinex-Net-PLUS/tree/94926c252a1d077504b12160ef7fb66ea1c10476/pretrained_model)
- Architecture: Learnable Retinex unfolding with implicit priors, initialization, iterative optimization and adjustment. The ++ extension adds cross-stage fusion for color restoration.
- Settings: [Source](https://github.com/AndersonYong/URetinex-Net-PLUS/blob/main/test.py)

Original URetinex-Net CVPR 2022 is distinct from the ++ variant. Do not substitute results or weights.

The author test.py uses target normal-light illumination to compute the gain when ratio=None; for unpaired or common input-only comparisons a fixed ratio selected before test is required. This must be a separate result.

Full TPAMI numerical tables not accessible in the verified public source; only author repository evaluation row entered.

<details>
<summary>Published benchmark results</summary>

| Dataset | Metrics | Source and protocol |
|---|---|---|
| LOL | MAE=0.0589, SSIM=0.8411, PSNR=23.826, LPIPS_COS=1.2115, LPIPS=0.2311, DISTS=0.1015 | [author_repository](https://github.com/AndersonYong/URetinex-Net-PLUS#evaluate): Authors' README states exact match to paper. Official default paired test uses target-derived illumination ratio when ratio=None; exact test manifest must be verified. |

</details>

## RetinexFormer

- Paper: [Retinexformer: One-stage Retinex-based Transformer for Low-light Image Enhancement](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf), ICCV 2023.
- Source: [Author implementation](https://github.com/caiyuanhao1998/Retinexformer) • [3b985f9be3e5c0204fd83f559e4aea7b643237c1](https://github.com/caiyuanhao1998/Retinexformer/tree/3b985f9be3e5c0204fd83f559e4aea7b643237c1).
- Weights: [author_download](https://huggingface.co/CaiYuanhao/Retinexformer)
- Architecture: One-stage illumination-guided Transformer for enhancement and restoration.
- Settings: [Source](https://github.com/caiyuanhao1998/Retinexformer#3-testing)

Use matching dataset YAML and checkpoint. Original ICCV standard mode disables GT_mean; optional --GT_mean uses the ground-truth mean to brighten results and must not be included in fair input-only comparison.

Do not use later NTIRE/competition weights as the ICCV benchmark default. UHD-LL official weights not verified.

<details>
<summary>Published benchmark results</summary>

| Dataset | Metrics | Source and protocol |
|---|---|---|
| LOL-v1 | PSNR=25.16, SSIM=0.845 | [own_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| LOL-v2 / Real_captured | PSNR=22.8, SSIM=0.84 | [own_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| LOL-v2 / Synthetic | PSNR=25.67, SSIM=0.93 | [own_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| SID | PSNR=24.44, SSIM=0.68 | [own_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| SMID | PSNR=29.15, SSIM=0.815 | [own_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| SDSD indoor | PSNR=29.77, SSIM=0.896 | [own_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| SDSD outdoor | PSNR=29.84, SSIM=0.877 | [own_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| MIT-Adobe FiveK sRGB | PSNR=24.94 | [own_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): ICCV Table 2, sRGB output mode. |
| Complexity reported in ICCV Table 1 | Params_M=1.61, FLOPs_G=15.57 | [own_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Published complexity; use same input and counting conventions for local CPU/GPU comparisons. |

</details>

## Zero-DCE

- Paper: [Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf), CVPR 2020.
- Source: [Author implementation](https://github.com/Li-Chongyi/Zero-DCE) • [e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd](https://github.com/Li-Chongyi/Zero-DCE/tree/e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd).
- Weights: [author_repository](https://github.com/Li-Chongyi/Zero-DCE/tree/e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd/Zero-DCE_code/snapshots)
- Architecture: Predicts per-pixel RGB curves and iteratively maps image intensity using eight enhancement steps. Training objectives do not need reference images.
- Settings: [Source](https://github.com/Li-Chongyi/Zero-DCE/blob/master/Zero-DCE_code/lowlight_train.py)

Zero-DCE training loss needs only input images. The project must not force paired losses or confuse Zero-DCE++ journal extension with the original CVPR method.

MAE scale and PI user-study protocols differ from some modern implementations. No original UHD-LL result or checkpoint verified.

<details>
<summary>Published benchmark results</summary>

| Dataset | Metrics | Source and protocol |
|---|---|---|
| SICE Part2 | PSNR=16.57, SSIM=0.59, MAE=98.78 | [own_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 2, SICE Part2 subset; PSNR/SSIM plus MAE on authors' scale, not necessarily same aggregation as this project's MAE. |
| NPE | US=3.81, PI=2.84 | [own_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| LIME | US=3.8, PI=2.76 | [own_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| MEF | US=4.13, PI=2.43 | [own_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| DICM | US=3.52, PI=3.04 | [own_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| VV | US=3.24, PI=3.33 | [own_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| All 202 images (authors' average) | US=3.7, PI=2.88 | [own_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| LOL (100 test pairs, RUAS protocol) | PSNR=15.512, SSIM=0.553, LPIPS=0.718 | [independent_paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Liu_Retinex-Inspired_Unrolling_With_Cooperative_Prior_Architecture_Search_for_Low-Light_Image_CVPR_2021_paper.pdf): RUAS CVPR Table 1, paper states 689 training/search pairs and 100 sampled test pairs for LOL, not eval15. MIT test uses 100 pairs and 500 low-light training images. |
| MIT-Adobe FiveK (RUAS protocol) | PSNR=16.463, SSIM=0.764, LPIPS=0.193 | [independent_paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Liu_Retinex-Inspired_Unrolling_With_Cooperative_Prior_Architecture_Search_for_Low-Light_Image_CVPR_2021_paper.pdf): RUAS CVPR Table 1, paper states 689 training/search pairs and 100 sampled test pairs for LOL, not eval15. MIT test uses 100 pairs and 500 low-light training images. |

</details>

## RUAS

- Paper: [Retinex-Inspired Unrolling With Cooperative Prior Architecture Search for Low-Light Image Enhancement](https://openaccess.thecvf.com/content/CVPR2021/papers/Liu_Retinex-Inspired_Unrolling_With_Cooperative_Prior_Architecture_Search_for_Low-Light_Image_CVPR_2021_paper.pdf), CVPR 2021.
- Source: [Author implementation](https://github.com/KarelZhang/RUAS) • [f621bb19ceffbe27b2d9625bb806bc7cc60aea7b](https://github.com/KarelZhang/RUAS/tree/f621bb19ceffbe27b2d9625bb806bc7cc60aea7b).
- Weights: [author_repository](https://github.com/KarelZhang/RUAS/tree/f621bb19ceffbe27b2d9625bb806bc7cc60aea7b/ckpt)
- Architecture: Unrolls Retinex-inspired optimization with cooperative architecture search for illumination estimation and noise removal. Depending on learned dataset-specific architectures, enhancement-only and enhancement-plus-noise branches may differ.
- Settings: [Source](https://github.com/KarelZhang/RUAS#testing)

RUAS authors' dataset labeled LOL has 789 total pairs and a 100-pair test subset. Do not equate its Table 1 with LOL-v1 eval15. The independent Retinexformer table uses a separate protocol.

Architecture search and fixed-architecture training are distinct modes. Dataset-specific checkpoint choice must be logged. No verified author UHD-LL weights.

<details>
<summary>Published benchmark results</summary>

| Dataset | Metrics | Source and protocol |
|---|---|---|
| LOL (100 test pairs, author protocol) | PSNR=18.226, SSIM=0.717, LPIPS=0.354 | [own_paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Liu_Retinex-Inspired_Unrolling_With_Cooperative_Prior_Architecture_Search_for_Low-Light_Image_CVPR_2021_paper.pdf): RUAS CVPR Table 1, paper states 689 training/search pairs and 100 sampled test pairs for LOL, not eval15. MIT test uses 100 pairs and 500 low-light training images. |
| MIT-Adobe FiveK (author protocol) | PSNR=20.83, SSIM=0.854, LPIPS=0.141 | [own_paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Liu_Retinex-Inspired_Unrolling_With_Cooperative_Prior_Architecture_Search_for_Low-Light_Image_CVPR_2021_paper.pdf): RUAS CVPR Table 1, paper states 689 training/search pairs and 100 sampled test pairs for LOL, not eval15. MIT test uses 100 pairs and 500 low-light training images. |
| LOL-v1 | PSNR=18.23, SSIM=0.72 | [independent_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| LOL-v2 / Real_captured | PSNR=18.37, SSIM=0.723 | [independent_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| LOL-v2 / Synthetic | PSNR=16.55, SSIM=0.652 | [independent_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| SID | PSNR=18.44, SSIM=0.581 | [independent_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| SMID | PSNR=25.88, SSIM=0.744 | [independent_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| SDSD indoor | PSNR=23.17, SSIM=0.696 | [independent_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |
| SDSD outdoor | PSNR=23.84, SSIM=0.743 | [independent_paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf): Retinexformer ICCV Table 1; paper trains/evaluates benchmark-specific models. Standard results, without optional GT_mean. |

</details>

## LIME

- Paper: [LIME: Low-Light Image Enhancement via Illumination Map Estimation](https://doi.org/10.1109/TIP.2016.2639450), IEEE TIP 2017.
- Source: [Author implementation](https://sites.google.com/view/xjguo/lime).
- Weights: not_applicable_training_free
- Architecture: Training-free illumination map estimation from maximum RGB intensity and structure-weighted refinement. Two original MATLAB solver modes: exactS and spedupS.
- Settings: [Source](https://sites.google.com/view/xjguo/lime)

Traditional, non-trainable algorithm; training and checkpoint selectors are not applicable. Report algorithm parameters and solver instead.

If a Python port is used, label it as an implementation/port, not the official author's MATLAB default. Author download was linked but could not be opened; no original paper quantitative HDR table was verified. Values shown come from independently published comparison papers.

<details>
<summary>Published benchmark results</summary>

| Dataset | Metrics | Source and protocol |
|---|---|---|
| LOL-v1 | PSNR=16.7586, SSIM=0.5644, LOE=817.2, LOE_ref=1342.4, NIQE=9.1272, DeltaE=14.9474 | [independent_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 1, competitor LIME. Authors' specialized NIQE protocol. |
| LIME excluding #6 | NIQE=3.5181 | [independent_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| LIME #6 only | NIQE=11.8101 | [independent_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| NPE | NIQE=3.8422 | [independent_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| MEF | NIQE=3.8765 | [independent_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| DICM | NIQE=3.6642 | [independent_paper](https://cic.tju.edu.cn/faculty/zhangjiawan/Jiawan_Zhang_files/paper/zhangyonghua2021.pdf): KinD++ IJCV Table 2, unpaired images; LIME image #6 is reported separately. NIQE uses authors' retrained natural-image statistics, not necessarily equivalent to other NIQE implementations. |
| SICE Part2 | PSNR=16.17, SSIM=0.57, MAE=108.12 | [independent_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 2, SICE Part2 subset; PSNR/SSIM plus MAE on authors' scale, not necessarily same aggregation as this project's MAE. |
| NPE | US=3.78, PI=3.05 | [independent_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| LIME | US=3.95, PI=3 | [independent_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| MEF | US=3.71, PI=2.78 | [independent_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| DICM | US=3.31, PI=3.35 | [independent_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| VV | US=3.21, PI=3.03 | [independent_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| All 202 images (authors' average) | US=3.59, PI=3.04 | [independent_paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf): Zero-DCE CVPR Table 1, unpaired sets, published PI (lower better) and human user-study rating (higher better), 202 images overall. |
| LOL (100 test pairs, RUAS protocol) | PSNR=14.916, SSIM=0.516, LPIPS=0.746 | [independent_paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Liu_Retinex-Inspired_Unrolling_With_Cooperative_Prior_Architecture_Search_for_Low-Light_Image_CVPR_2021_paper.pdf): RUAS CVPR Table 1, paper states 689 training/search pairs and 100 sampled test pairs for LOL, not eval15. MIT test uses 100 pairs and 500 low-light training images. |
| MIT-Adobe FiveK (RUAS protocol) | PSNR=17.788, SSIM=0.826, LPIPS=0.162 | [independent_paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Liu_Retinex-Inspired_Unrolling_With_Cooperative_Prior_Architecture_Search_for_Low-Light_Image_CVPR_2021_paper.pdf): RUAS CVPR Table 1, paper states 689 training/search pairs and 100 sampled test pairs for LOL, not eval15. MIT test uses 100 pairs and 500 low-light training images. |

</details>



### LIME — historical project Python port

The project quality workflow calls [pvnieo/Low-light-Image-Enhancement](https://github.com/pvnieo/Low-light-Image-Enhancement/tree/a5ce883268b97d1dac09b82cadc6668fb4db9bc2), not the original author MATLAB demo. See the [historical workflow source](https://github.com/human-centered-computing/tapetum-framework/blob/682aa97988998a94ab1fa223bd5b1cea2d076a34/TAPETUM/RetinexTapetum/retinextapetum_v1_all_models.py#L23995-L24022). The previous quality settings were gamma=0.6, lambda=0.15, sigma=3, eps=0.001, dual=False. The historical port revision was not recorded. A simple Gaussian blur in the old profiling path is not equivalent to this solver.
