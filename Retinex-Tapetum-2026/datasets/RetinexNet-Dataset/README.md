# RetinexNet-Dataset

A local, reproducible assembly of the training/evaluation split described by Wei et al., *Deep Retinex Decomposition for Low-Light Enhancement* (BMVC 2018), §3 and §4.1. This is an assembly recipe, not a newly authored dataset or an independent release of the images.

| Source | Train pairs | Test pairs |
|---|---:|---:|
| LOL (real captured) | 485 | 15 |
| BrighteningTrain (RAISE-derived synthetic) | 1,000 | 0 |
| Total | 1,485 | 15 |

Official sources:
- [Paper](https://arxiv.org/abs/1808.04560), [author project page](https://daooshee.github.io/BMVC2018website/), [official source code](https://github.com/weichen582/RetinexNet)
- [LOLdataset.zip](https://drive.google.com/file/d/157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB/view), 347,426,968 bytes, MD5 `b9f64b10fe26b6c7eccf841b1eca8acc`
- [BrighteningTrain.zip](https://drive.google.com/file/d/1G6fi9Kiu7CDnW2Sh7UQ5ikvScRv8Q14F/view), 466,146,101 bytes, MD5 `bec57735e101a5bf6083509988d8d32b`; 1,000 exact low/high pairs, RGB PNG, 384×384 in the actual archive. The paper describes 400×600; native sizes are preserved.
- RAISE source: [official dataset](https://loki.disi.unitn.it/RAISE/) and [original license](https://loki.disi.unitn.it/RAISE/data/RAISE_License.pdf); Duc-Tien Dang-Nguyen et al., *RAISE: a raw images dataset for digital image forensics* (MMSys 2015). Noncommercial research/teaching use only; retain copyright, license conditions and source on copies/derivatives. LOL image redistribution permission remains unverified.

The code license does not establish image redistribution rights. No raw images, archives or private Drive links are committed; obtain the originals via the author's project. The official LOL download may be temporarily quota-limited. An authorized existing standardized LOL-v1 backup can be used; its provenance must not be described as a byte-verified original archive.

```bash
python3 prepare.py --lol LOLdataset.zip --synthetic BrighteningTrain.zip --output "RetinexNet-Dataset"
```

The output is organized as `Train/Low`, `Train/Normal`, `Test/Low`, and `Test/Normal`. IDs carry source prefixes (`LOL-`, `RAISE-`); pairing, counts, PNG shape and SHA-256 hashes are validated, original bytes retained, and identical training/test pairs rejected. The local manifest records provenance. No input files are changed. The script refuses to overwrite an existing output split. The test set is not extended with synthetic images.

[Turkish](README-TR.md)
