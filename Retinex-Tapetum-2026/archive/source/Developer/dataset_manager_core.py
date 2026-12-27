"""Developer-isolated copy of the established 27-record Colab Dataset Manager core.
Only data acquisition/validation logic; no original notebook state or UI mutation."""
from __future__ import annotations
import os
from pathlib import Path
WORK_ROOT = Path(os.environ["HCC_DEVELOPER_MANAGER_WORK_ROOT"])
DATASETS_ROOT = Path(os.environ["HCC_DEVELOPER_MANAGER_DATASETS_ROOT"])
SOURCE_DIR = Path(__file__).resolve().parents[1]
import csv, os, re, sys, json, shutil, zipfile, tarfile, subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional
from PIL import Image
INFO_CSV = DATASETS_ROOT / "info.csv"
DOWNLOAD_ROOT = WORK_ROOT / "_work" / "download"
EXTRACT_ROOT = WORK_ROOT / "_work" / "extract"
NORMALIZED_ROOT = WORK_ROOT / "_work" / "normalized"
os.environ["KAGGLEHUB_CACHE"] = str(WORK_ROOT / "_work" / "kaggle_cache")

DATASETS = {
    # ------------------------------------------------------------------
    # Klasik eşleştirilmiş veri setleri
    # ------------------------------------------------------------------
    "LOL-v1": {
        "dataset_name": "LOL-v1",
        "variant": "",
        "mode": "paired",
        "local_folder": DATASETS_ROOT / "LOL-v1",
        "source_type": "lol_v1",
        "official_page": "https://daooshee.github.io/BMVC2018website/",
        "direct_download_url": "",
        "expected_train_low": 485,
        "expected_train_normal": 485,
        "expected_test_low": 15,
        "expected_test_normal": 15,
        "expected_pair_count": 500,
        "expected_physical_file_count": 1000,
        "unit_type": "pair",
        "requires_manual_download": False,
        "requires_raw_processing": False,
        "description": "Orijinal eşleştirilmiş LOL-v1 veri seti.",
    },
    "LOL-v2 / Real_captured": {
        "dataset_name": "LOL-v2",
        "variant": "Real_captured",
        "mode": "paired",
        "local_folder": DATASETS_ROOT / "LOL-v2" / "Real_captured",
        "source_type": "lol_v2_real",
        "official_page": "https://github.com/flyywh/CVPR-2020-Semi-Low-Light",
        "direct_download_url": "",
        "expected_train_low": 689,
        "expected_train_normal": 689,
        "expected_test_low": 100,
        "expected_test_normal": 100,
        "expected_pair_count": 789,
        "expected_physical_file_count": 1578,
        "unit_type": "pair",
        "requires_manual_download": False,
        "requires_raw_processing": False,
        "description": "LOL-v2 gerçek çekim eşleştirilmiş alt kümesi.",
    },
    "LOL-v2 / Synthetic": {
        "dataset_name": "LOL-v2",
        "variant": "Synthetic",
        "mode": "paired",
        "local_folder": DATASETS_ROOT / "LOL-v2" / "Synthetic",
        "source_type": "lol_v2_synthetic",
        "official_page": "https://github.com/flyywh/CVPR-2020-Semi-Low-Light",
        "direct_download_url": "",
        "expected_train_low": 900,
        "expected_train_normal": 900,
        "expected_test_low": 100,
        "expected_test_normal": 100,
        "expected_pair_count": 1000,
        "expected_physical_file_count": 2000,
        "unit_type": "pair",
        "requires_manual_download": False,
        "requires_raw_processing": False,
        "description": "LOL-v2 sentetik eşleştirilmiş alt kümesi.",
    },
    "UHD-LL down4": {
        "dataset_name": "UHD-LL down4",
        "variant": "",
        "mode": "paired",
        "local_folder": DATASETS_ROOT / "UHD-LL down4",
        "source_type": "uhd_ll",
        "official_page": "https://github.com/Li-Chongyi/UHDFour_code",
        "direct_download_url": "",
        "download_method": "google_drive",
        "expected_train_low": 2000,
        "expected_train_normal": 2000,
        "expected_test_low": 150,
        "expected_test_normal": 150,
        "expected_pair_count": 2150,
        "expected_physical_file_count": 4300,
        "unit_type": "pair",
        "requires_manual_download": False,
        "requires_raw_processing": False,
        "description": "Çözünürlüğü düşürülmüş UHD-LL eşleştirilmiş veri seti.",
    },
    "UHD-LL 4K": {
        "dataset_name": "UHD-LL 4K",
        "variant": "",
        "mode": "paired",
        "local_folder": DATASETS_ROOT / "UHD-LL 4K",
        "source_type": "uhd_ll",
        "official_page": "https://github.com/Li-Chongyi/UHDFour_code",
        "direct_download_url": "",
        "download_method": "google_drive",
        "expected_train_low": 2000,
        "expected_train_normal": 2000,
        "expected_test_low": 150,
        "expected_test_normal": 150,
        "expected_pair_count": 2150,
        "expected_physical_file_count": 4300,
        "unit_type": "pair",
        "requires_manual_download": False,
        "requires_raw_processing": False,
        "description": "Özgün çözünürlükte UHD-LL eşleştirilmiş veri seti.",
    },
    "LSRW / Huawei": {
        "dataset_name": "LSRW",
        "variant": "Huawei",
        "mode": "paired",
        "local_folder": DATASETS_ROOT / "LSRW" / "Huawei",
        "source_type": "generic_paired",
        "official_page": "https://github.com/JianghaiSCU/R2RNet",
        "direct_download_url": "",
        "download_note": "Resmî R2RNet arşivi Baidu Pan üzerindedir. Tarayıcıdan indirip wmrr koduyla açın; sonra Drive veya dosya yükleme seçeneğini kullanın.",
        "download_method": "manual_browser",
        "archive_password": "",
        "expected_train_low": 2450,
        "expected_train_normal": 2450,
        "expected_test_low": 30,
        "expected_test_normal": 30,
        "expected_pair_count": 2480,
        "expected_physical_file_count": 4960,
        "unit_type": "pair",
        "requires_manual_download": True,
        "requires_raw_processing": False,
        "description": "LSRW Huawei eşleştirilmiş alt kümesi.",
    },
    "LSRW / Nikon": {
        "dataset_name": "LSRW",
        "variant": "Nikon",
        "mode": "paired",
        "local_folder": DATASETS_ROOT / "LSRW" / "Nikon",
        "source_type": "generic_paired",
        "official_page": "https://github.com/JianghaiSCU/R2RNet",
        "direct_download_url": "",
        "download_note": "Resmî R2RNet arşivi Baidu Pan üzerindedir. Tarayıcıdan indirip wmrr koduyla açın; sonra Drive veya dosya yükleme seçeneğini kullanın.",
        "download_method": "manual_browser",
        "archive_password": "",
        "expected_train_low": 3150,
        "expected_train_normal": 3150,
        "expected_test_low": 20,
        "expected_test_normal": 20,
        "expected_pair_count": 3170,
        "expected_physical_file_count": 6340,
        "unit_type": "pair",
        "requires_manual_download": True,
        "requires_raw_processing": False,
        "description": "LSRW Nikon eşleştirilmiş alt kümesi.",
    },
    "LoLI-Street": {
        "dataset_name": "LoLI-Street",
        "variant": "",
        "mode": "paired",
        "local_folder": DATASETS_ROOT / "LoLI-Street",
        "source_type": "generic_paired",
        "official_page": "https://github.com/tanvirnwu/TriFuse_ACCV_2024",
        "direct_download_url": "",
        "alternate_download_url": "https://www.kaggle.com/datasets/tanvirnwu/loli-street-low-light-image-enhancement-of-street",
        "download_method": "google_drive",
        "expected_train_low": None,
        "expected_train_normal": None,
        "expected_test_low": None,
        "expected_test_normal": None,
        "expected_pair_count": None,
        "expected_physical_file_count": None,
        "unit_type": "pair",
        "requires_manual_download": False,
        "requires_raw_processing": False,
        "description": "Eşleştirilmiş düşük ışıklı sokak görüntüleri.",
    },

    # ------------------------------------------------------------------
    # Çok pozlamalı / karmaşık eşleştirilmiş veri setleri
    # ------------------------------------------------------------------
    "SICE": {
        "dataset_name": "SICE",
        "variant": "",
        "mode": "multi_exposure",
        "local_folder": DATASETS_ROOT / "SICE",
        "source_type": "multi_exposure",
        "official_page": "https://1drv.ms/u/s!AoPRJmiD24UphAlaTIekdMLwLZnA?e=WxrfOa",
        "direct_download_url": "",
        "download_note": "Resmî OneDrive paylaşım adresidir. Arşivi tarayıcıdan indirip Drive veya dosya yükleme seçeneğiyle alın.",
        "download_method": "manual_browser",
        "archive_password": "",
        "expected_scene_count": 589,
        "expected_sequence_count": 589,
        "expected_physical_file_count": 4413,
        "unit_type": "sequence",
        "requires_manual_download": True,
        "requires_raw_processing": False,
        "description": "Çok pozlamalı diziler. Düşük ışık ve referans seçimi açıkça yapılmalıdır.",
    },
    "DarkVision / Static": {
        "dataset_name": "DarkVision",
        "variant": "Static",
        "mode": "multi_exposure",
        "local_folder": DATASETS_ROOT / "DarkVision" / "Static",
        "source_type": "multi_exposure",
        "official_page": "https://www.sciopen.com/article/10.26599/CVM.2025.9450461",
        "direct_download_url": "https://www.sciopen.com/article/10.26599/CVM.2025.9450461",
        "download_note": "Yazarların doğrulanmış bir açık arşiv adresi bulunmuyor. Makale sayfasından veri seti erişim koşullarını inceleyin.",
        "download_method": "manual_contact",
        "expected_scene_count": 900,
        "expected_sequence_count": None,
        "expected_physical_file_count": None,
        "unit_type": "scene",
        "requires_manual_download": True,
        "requires_raw_processing": False,
        "description": "Sabit sahneli, çok kameralı ve çok aydınlatmalı DarkVision alt kümesi.",
    },
    "DarkVision / Dynamic": {
        "dataset_name": "DarkVision",
        "variant": "Dynamic",
        "mode": "multi_exposure",
        "local_folder": DATASETS_ROOT / "DarkVision" / "Dynamic",
        "source_type": "multi_exposure",
        "official_page": "https://www.sciopen.com/article/10.26599/CVM.2025.9450461",
        "direct_download_url": "https://www.sciopen.com/article/10.26599/CVM.2025.9450461",
        "download_note": "Yazarların doğrulanmış bir açık arşiv adresi bulunmuyor. Makale sayfasından veri seti erişim koşullarını inceleyin.",
        "download_method": "manual_contact",
        "expected_scene_count": 32,
        "expected_sequence_count": 32,
        "expected_physical_file_count": None,
        "unit_type": "sequence",
        "requires_manual_download": True,
        "requires_raw_processing": False,
        "description": "Dinamik video tabanlı DarkVision alt kümesi.",
    },
    "LENVIZ": {
        "dataset_name": "LENVIZ",
        "variant": "",
        "mode": "multi_exposure",
        "local_folder": DATASETS_ROOT / "LENVIZ",
        "source_type": "multi_exposure",
        "official_page": "https://github.com/rosauravidal/LENVIZ",
        "direct_download_url": "https://huggingface.co/datasets/rosauravidal/LENVIZ",
        "download_note": "Hugging Face deposunda eğitim verisi bulunur. Test verisi erişim formu gerektirir. Eğitim deposu yaklaşık 675 GB boyutundadır.",
        "access_url": "",
        "download_method": "huggingface_dataset",
        "expected_scene_count": 24000,
        "expected_sequence_count": None,
        "expected_physical_file_count": 230000,
        "unit_type": "scene",
        "requires_manual_download": True,
        "requires_raw_processing": False,
        "description": "Yüksek çözünürlüklü çok pozlamalı gece görüşü veri seti.",
    },

    # ------------------------------------------------------------------
    # RAW ve çok kipli veri setleri
    # ------------------------------------------------------------------
    "SID / Sony": {
        "dataset_name": "SID",
        "variant": "Sony",
        "mode": "raw_paired",
        "local_folder": DATASETS_ROOT / "SID" / "Sony",
        "source_type": "raw_paired",
        "official_page": "https://cchen156.github.io/SID.html",
        "direct_download_url": "https://storage.googleapis.com/isl-datasets/SID/Sony.zip",
        "expected_physical_file_count": None,
        "unit_type": "raw_pair",
        "requires_manual_download": False,
        "requires_raw_processing": True,
        "description": "Sony RAW kısa ve uzun pozlama alt kümesi.",
    },
    "SID / Fuji": {
        "dataset_name": "SID",
        "variant": "Fuji",
        "mode": "raw_paired",
        "local_folder": DATASETS_ROOT / "SID" / "Fuji",
        "source_type": "raw_paired",
        "official_page": "https://cchen156.github.io/SID.html",
        "direct_download_url": "https://storage.googleapis.com/isl-datasets/SID/Fuji.zip",
        "expected_physical_file_count": None,
        "unit_type": "raw_pair",
        "requires_manual_download": False,
        "requires_raw_processing": True,
        "description": "Fuji RAW kısa ve uzun pozlama alt kümesi.",
    },
    "LLVIP": {
        "dataset_name": "LLVIP",
        "variant": "",
        "mode": "multimodal_paired",
        "local_folder": DATASETS_ROOT / "LLVIP",
        "source_type": "multimodal_paired",
        "official_page": "https://bupt-ai-cz.github.io/LLVIP/",
        "direct_download_url": "",
        "archive_password": "",
        "alternate_download_url": "",
        "download_method": "google_drive",
        "expected_pair_count": 15488,
        "expected_physical_file_count": 30976,
        "unit_type": "visible_infrared_pair",
        "requires_manual_download": False,
        "requires_raw_processing": False,
        "description": "Görünür ve kızılötesi çiftler; klasik düşük/normal ışık referans veri seti değildir.",
    },

    # ------------------------------------------------------------------
    # Referanssız test veri setleri
    # ------------------------------------------------------------------
    "DICM": {
        "dataset_name": "DICM",
        "variant": "",
        "mode": "unpaired_test",
        "local_folder": DATASETS_ROOT / "DICM",
        "source_type": "unpaired_test",
        "official_page": "https://1drv.ms/f/s!AoPRJmiD24UphBNGBbsDmSwppNPf?e=2yGImv",
        "direct_download_url": "https://www.kaggle.com/datasets/mijancse12/onedrive-1-6-13-2026",
        "alternate_download_url": "",
        "kaggle_dataset_ref": "mijancse12/onedrive-1-6-13-2026",
        "source_root_aliases": ["DICM", "DICM-dataset", "DICM dataset"],
        "use_source_root_recursively": True,
        "allow_source_root_fallback": True,
        "download_note": "Paylaşılan Kaggle aynası kullanılır. Ortak paket geçici Colab önbelleğinde saklanır; diğer referanssız veri setleri yeniden kullanır.",
        "download_method": "kaggle_dataset",
        "archive_password": "",
        "expected_test_low": 69,
        "expected_physical_file_count": 69,
        "unit_type": "image",
        "requires_manual_download": False,
        "requires_raw_processing": False,
        "description": "Referanssız DICM test kümesi.",
    },
    "LIME": {
        "dataset_name": "LIME",
        "variant": "",
        "mode": "unpaired_test",
        "local_folder": DATASETS_ROOT / "LIME",
        "source_type": "unpaired_test",
        "official_page": "https://1drv.ms/f/s!AoPRJmiD24UphBNGBbsDmSwppNPf?e=2yGImv",
        "direct_download_url": "https://www.kaggle.com/datasets/mijancse12/onedrive-1-6-13-2026",
        "alternate_download_url": "",
        "kaggle_dataset_ref": "mijancse12/onedrive-1-6-13-2026",
        "source_root_aliases": ["LIME", "LIME-dataset", "LIME dataset"],
        "use_source_root_recursively": True,
        "download_note": "Ortak Kaggle aynası kullanılır. LIME klasörü bulunamazsa kurulum başka veri setini kullanmadan durur.",
        "download_method": "kaggle_dataset",
        "archive_password": "",
        "expected_test_low": 10,
        "expected_physical_file_count": 10,
        "unit_type": "image",
        "requires_manual_download": False,
        "requires_raw_processing": False,
        "description": "Referanssız LIME test kümesi.",
    },
    "MEF": {
        "dataset_name": "MEF",
        "variant": "",
        "mode": "unpaired_test",
        "local_folder": DATASETS_ROOT / "MEF",
        "source_type": "unpaired_test",
        "official_page": "https://1drv.ms/f/s!AoPRJmiD24UphBNGBbsDmSwppNPf?e=2yGImv",
        "direct_download_url": "https://www.kaggle.com/datasets/mijancse12/onedrive-1-6-13-2026",
        "alternate_download_url": "",
        "kaggle_dataset_ref": "mijancse12/onedrive-1-6-13-2026",
        "source_root_aliases": ["MEF", "MEF-dataset", "MEF dataset"],
        "use_source_root_recursively": True,
        "download_note": "Ortak Kaggle aynası kullanılır. Özgün dizi klasörleri MEF kökünün altında aranır.",
        "download_method": "kaggle_dataset",
        "archive_password": "",
        "expected_sequence_count": 17,
        "expected_test_low": None,
        "expected_physical_file_count": 130,
        "unit_type": "sequence",
        "requires_manual_download": False,
        "requires_raw_processing": False,
        "description": "17 çok pozlamalı dizi; fiziksel dosya sayısı 130 olabilir.",
    },
    "NPE": {
        "dataset_name": "NPE",
        "variant": "",
        "mode": "unpaired_test",
        "local_folder": DATASETS_ROOT / "NPE",
        "source_type": "unpaired_test",
        "official_page": "https://1drv.ms/f/s!AoPRJmiD24UphBNGBbsDmSwppNPf?e=2yGImv",
        "direct_download_url": "https://www.kaggle.com/datasets/mijancse12/onedrive-1-6-13-2026",
        "alternate_download_url": "",
        "kaggle_dataset_ref": "mijancse12/onedrive-1-6-13-2026",
        "source_root_aliases": ["NPE", "NPE-dataset", "NPE dataset"],
        "use_source_root_recursively": True,
        "download_note": "Ortak Kaggle aynası kullanılır. NPE klasörü kesin olarak tanımlanmalıdır.",
        "download_method": "kaggle_dataset",
        "archive_password": "",
        "expected_test_low": 85,
        "expected_physical_file_count": 85,
        "unit_type": "image",
        "requires_manual_download": False,
        "requires_raw_processing": False,
        "description": "Referanssız NPE test kümesi.",
    },
    "VV": {
        "dataset_name": "VV",
        "variant": "",
        "mode": "unpaired_test",
        "local_folder": DATASETS_ROOT / "VV",
        "source_type": "unpaired_test",
        "official_page": "https://1drv.ms/f/s!AoPRJmiD24UphBNGBbsDmSwppNPf?e=2yGImv",
        "direct_download_url": "https://www.kaggle.com/datasets/mijancse12/onedrive-1-6-13-2026",
        "alternate_download_url": "",
        "kaggle_dataset_ref": "mijancse12/onedrive-1-6-13-2026",
        "source_root_aliases": ["VV", "VV-dataset", "VV dataset"],
        "use_source_root_recursively": True,
        "download_note": "Ortak Kaggle aynası kullanılır. VV klasörü kesin olarak tanımlanmalıdır.",
        "download_method": "kaggle_dataset",
        "archive_password": "",
        "expected_test_low": 24,
        "expected_physical_file_count": 24,
        "unit_type": "image",
        "requires_manual_download": False,
        "requires_raw_processing": False,
        "description": "Referanssız VV test kümesi.",
    },
    "ExDark / Full": {
        "dataset_name": "ExDark",
        "variant": "Full",
        "mode": "detection_unpaired",
        "local_folder": DATASETS_ROOT / "ExDark" / "Full",
        "source_type": "detection_unpaired",
        "official_page": "https://github.com/cs-chan/Exclusively-Dark-Image-Dataset",
        "direct_download_url": "",
        "download_note": "Tüm ExDark sürümleri aynı resmî arşivi kullanır. Resmî bölümler Groundtruth/imageclasslist.txt dosyasında belirtilir (eğitim=1, doğrulama=2, test=3).",
        "annotation_download_url": "",
        "download_method": "google_drive",
        "expected_test_low": 7363,
        "expected_physical_file_count": 7363,
        "unit_type": "image",
        "requires_manual_download": False,
        "requires_raw_processing": False,
        "description": "Tam ExDark görüntü koleksiyonu.",
    },
    "ExDark / Train": {
        "dataset_name": "ExDark",
        "variant": "Train",
        "mode": "detection_unpaired",
        "local_folder": DATASETS_ROOT / "ExDark" / "Train",
        "source_type": "detection_unpaired",
        "official_page": "https://github.com/cs-chan/Exclusively-Dark-Image-Dataset",
        "direct_download_url": "",
        "download_note": "Tüm ExDark sürümleri aynı resmî arşivi kullanır. Resmî bölümler Groundtruth/imageclasslist.txt dosyasında belirtilir (eğitim=1, doğrulama=2, test=3).",
        "annotation_download_url": "",
        "download_method": "manual_browser",
        "expected_test_low": 3000,
        "expected_physical_file_count": 3000,
        "unit_type": "image",
        "requires_manual_download": True,
        "requires_raw_processing": False,
        "description": "Referanssız iyileştirme için ExDark eğitim bölümü.",
    },
    "ExDark / Validation": {
        "dataset_name": "ExDark",
        "variant": "Validation",
        "mode": "detection_unpaired",
        "local_folder": DATASETS_ROOT / "ExDark" / "Validation",
        "source_type": "detection_unpaired",
        "official_page": "https://github.com/cs-chan/Exclusively-Dark-Image-Dataset",
        "direct_download_url": "",
        "download_note": "Tüm ExDark sürümleri aynı resmî arşivi kullanır. Resmî bölümler Groundtruth/imageclasslist.txt dosyasında belirtilir (eğitim=1, doğrulama=2, test=3).",
        "annotation_download_url": "",
        "download_method": "manual_browser",
        "expected_test_low": 1800,
        "expected_physical_file_count": 1800,
        "unit_type": "image",
        "requires_manual_download": True,
        "requires_raw_processing": False,
        "description": "ExDark doğrulama bölümü.",
    },
    "ExDark / Test": {
        "dataset_name": "ExDark",
        "variant": "Test",
        "mode": "detection_unpaired",
        "local_folder": DATASETS_ROOT / "ExDark" / "Test",
        "source_type": "detection_unpaired",
        "official_page": "https://github.com/cs-chan/Exclusively-Dark-Image-Dataset",
        "direct_download_url": "",
        "download_note": "Tüm ExDark sürümleri aynı resmî arşivi kullanır. Resmî bölümler Groundtruth/imageclasslist.txt dosyasında belirtilir (eğitim=1, doğrulama=2, test=3).",
        "annotation_download_url": "",
        "download_method": "manual_browser",
        "expected_test_low": 2563,
        "expected_physical_file_count": 2563,
        "unit_type": "image",
        "requires_manual_download": True,
        "requires_raw_processing": False,
        "description": "ExDark test bölümü.",
    },
    "DARK FACE / Labeled": {
        "dataset_name": "DARK FACE",
        "variant": "Labeled",
        "mode": "detection_unpaired",
        "local_folder": DATASETS_ROOT / "DARK FACE" / "Labeled",
        "source_type": "detection_unpaired",
        "official_page": "https://flyywh.github.io/CVPRW2019LowLight/",
        "direct_download_url": "",
        "download_note": "Resmî DARK FACE eğitim/doğrulama arşivi. Otomatik keşif ayıramıyorsa etiketli görüntü klasörünü seçin.",
        "download_method": "manual_browser",
        "expected_test_low": 6000,
        "expected_physical_file_count": 6000,
        "unit_type": "image",
        "requires_manual_download": True,
        "requires_raw_processing": False,
        "description": "Etiketli düşük ışıklı yüz görüntüleri.",
    },
    "DARK FACE / Unlabeled": {
        "dataset_name": "DARK FACE",
        "variant": "Unlabeled",
        "mode": "detection_unpaired",
        "local_folder": DATASETS_ROOT / "DARK FACE" / "Unlabeled",
        "source_type": "detection_unpaired",
        "official_page": "https://flyywh.github.io/CVPRW2019LowLight/",
        "direct_download_url": "",
        "download_note": "Resmî DARK FACE eğitim/doğrulama arşivi. Otomatik keşif ayıramıyorsa etiketsiz görüntü klasörünü seçin.",
        "download_method": "manual_browser",
        "expected_test_low": 9000,
        "expected_physical_file_count": 9000,
        "unit_type": "image",
        "requires_manual_download": True,
        "requires_raw_processing": False,
        "description": "Etiketsiz düşük ışıklı yüz görüntüleri.",
    },
    "DARK FACE / Holdout Test": {
        "dataset_name": "DARK FACE",
        "variant": "Holdout_Test",
        "mode": "detection_unpaired",
        "local_folder": DATASETS_ROOT / "DARK FACE" / "Holdout_Test",
        "source_type": "detection_unpaired",
        "official_page": "https://flyywh.github.io/CVPRW2019LowLight/",
        "direct_download_url": "",
        "download_note": "Bu adreste yalnız örnek test görüntüleri yayımlanır. 4.000 görüntülük tam ayrılmış test kümesi yarışma denetimindedir; doğrulanmış açık arşivi yoktur.",
        "download_method": "manual_sample_only",
        "expected_test_low": 4000,
        "expected_physical_file_count": 4000,
        "unit_type": "image",
        "requires_manual_download": True,
        "requires_raw_processing": False,
        "description": "DARK FACE ayrılmış test görüntüleri.",
    },
}

KAGGLE_SHARED_DATASET_KEYS = ["DICM", "LIME", "MEF", "NPE", "VV"]

# ============================================================
# AYARLAR
# ============================================================

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp",
    ".ppm", ".pgm",
}
RAW_EXTENSIONS = {
    ".arw", ".raf", ".dng", ".cr2", ".cr3", ".nef", ".rw2",
}
ANNOTATION_EXTENSIONS = {
    ".txt", ".xml", ".json", ".csv", ".mat",
}

ALLOW_SORTED_ORDER_FALLBACK = False
# False daha güvenlidir. Görüntüler yalnız sıralarına göre sessizce eşleştirilmez.

BACKUP_LABEL = "invalid"

INFO_COLUMNS = [
    "dataset_name",
    "dataset_variant",
    "mode",
    "unit_type",
    "status",
    "local_path",
    "official_page",
    "download_url",
    "alternate_download_url",
    "access_url",
    "download_method",
    "download_note",
    "annotation_download_url",
    "archive_password",
    "checked_at",
    "installed_at",
    "backup_path",
    "requires_manual_download",
    "requires_raw_processing",
    "expected_scene_count",
    "expected_sequence_count",
    "expected_pair_count",
    "expected_physical_file_count",
    "expected_train_low",
    "expected_train_normal",
    "expected_test_low",
    "expected_test_normal",
    "actual_scene_count",
    "actual_sequence_count",
    "actual_train_low",
    "actual_train_normal",
    "actual_test_low",
    "actual_test_normal",
    "actual_pair_count",
    "actual_image_file_count",
    "actual_raw_file_count",
    "actual_annotation_file_count",
    "same_train_filenames",
    "same_test_filenames",
    "filename_changed",
    "original_filename_examples",
    "normalized_filename_format",
    "corrupted_or_failed_count",
    "unmatched_low_count",
    "unmatched_normal_count",
    "notes",
]

# ============================================================
# GENEL YARDIMCI İŞLEVLER
# ============================================================

def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")

def natural_key(value):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(value))
    ]

def normalize_folder_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def clean_directory(path: Path) -> Path:
    path = Path(path).resolve()
    root = WORK_ROOT.resolve()
    if path == root or root not in path.parents:
        raise ValueError("Yalnız geçici Colab çalışma klasörü temizlenebilir.")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def files_with_extensions(folder: Path, extensions: set[str], recursive=True):
    folder = Path(folder)
    if not folder.exists():
        return []
    iterator = folder.rglob("*") if recursive else folder.glob("*")
    return sorted(
        [
            path for path in iterator
            if path.is_file() and path.suffix.lower() in extensions and not any(part in ('Tensors','Visuals') for part in path.relative_to(folder).parts)
        ],
        key=lambda path: natural_key(path.relative_to(folder).as_posix()),
    )

def image_files(folder: Path, recursive=True):
    return files_with_extensions(folder, IMAGE_EXTENSIONS, recursive)

def raw_files(folder: Path, recursive=True):
    return files_with_extensions(folder, RAW_EXTENSIONS, recursive)

def annotation_files(folder: Path, recursive=True):
    return files_with_extensions(folder, ANNOTATION_EXTENSIONS, recursive)

def print_header(title: str) -> None:
    print("\n" + "=" * 84)
    print(title)
    print("=" * 84)

def safe_filename_stem(stem: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(stem)).strip("._-")
    return stem or "image"

def expected_matches(actual: int, expected) -> bool:
    return expected is None or expected == "" or int(expected) == actual

def verify_image(path: Path) -> None:
    with Image.open(path) as image:
        image.verify()

def copy_preserving_original(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    verify_image(source)
    shutil.copy2(source, destination)

# ============================================================
# VERİ SETİ ENVANTERİ (INFO.CSV)
# ============================================================

def read_info_rows():
    if not INFO_CSV.exists():
        return []
    with INFO_CSV.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))

def write_info_rows(rows):
    INFO_CSV.parent.mkdir(parents=True, exist_ok=True)
    temp = INFO_CSV.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=INFO_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in INFO_COLUMNS})
    temp.replace(INFO_CSV)

def upsert_info_row(dataset_key: str, row: dict) -> None:
    config = DATASETS[dataset_key]
    name = config["dataset_name"]
    variant = config.get("variant", "")

    rows = [
        existing for existing in read_info_rows()
        if not (
            existing.get("dataset_name") == name
            and existing.get("dataset_variant", "") == variant
        )
    ]
    rows.append({column: row.get(column, "") for column in INFO_COLUMNS})
    rows.sort(key=lambda item: (
        item.get("dataset_name", "").lower(),
        item.get("dataset_variant", "").lower(),
    ))
    write_info_rows(rows)

def base_info_row(dataset_key: str) -> dict:
    config = DATASETS[dataset_key]
    row = {
        "dataset_name": config["dataset_name"],
        "dataset_variant": config.get("variant", ""),
        "mode": config["mode"],
        "unit_type": config.get("unit_type", ""),
        "local_path": str(config["local_folder"]),
        "official_page": config.get("official_page", ""),
        "download_url": config.get("direct_download_url", ""),
        "alternate_download_url": config.get("alternate_download_url", ""),
        "access_url": config.get("access_url", ""),
        "download_method": config.get("download_method", "auto"),
        "download_note": config.get("download_note", ""),
        "annotation_download_url": config.get("annotation_download_url", ""),
        "archive_password": config.get("archive_password", ""),
        "requires_manual_download": config.get("requires_manual_download", False),
        "requires_raw_processing": config.get("requires_raw_processing", False),
        "normalized_filename_format": (
            "Original extensions are preserved. Paired Low and Normal files "
            "must have identical complete filenames."
        ),
    }
    for key in (
        "expected_scene_count",
        "expected_sequence_count",
        "expected_pair_count",
        "expected_physical_file_count",
        "expected_train_low",
        "expected_train_normal",
        "expected_test_low",
        "expected_test_normal",
    ):
        row[key] = config.get(key, "")
    return row

# ============================================================
# İNDİRME VE ARŞİV AÇMA
# ============================================================

def is_google_local_folder_url(url: str) -> bool:
    return "drive.google.com" in url and "/folders/" in url

def is_google_drive_url(url: str) -> bool:
    return "drive.google.com" in url or "docs.google.com" in url

def is_huggingface_dataset_url(url: str) -> bool:
    return "huggingface.co/datasets/" in str(url)

def is_kaggle_dataset_url(url: str) -> bool:
    return "kaggle.com/datasets/" in str(url)

def kaggle_dataset_handle(url_or_handle: str) -> str:
    value = str(url_or_handle).strip()
    match = re.search(
        r"kaggle\.com/datasets/([^/?#]+/[^/?#]+)",
        value,
    )
    handle = match.group(1) if match else value.strip("/")
    if not re.fullmatch(r"[^/\s]+/[^/\s]+", handle):
        raise ValueError(
            "Kaggle dataset handle must use the owner/dataset format."
        )
    return handle

def huggingface_dataset_repo_id(url: str) -> str:
    match = re.search(r"huggingface\.co/datasets/([^/?#]+/[^/?#]+)", str(url))
    if not match:
        raise ValueError("Hugging Face dataset repository ID could not be parsed.")
    return match.group(1)

def extract_google_drive_file_id(url: str) -> Optional[str]:
    for pattern in (
        r"/file/d/([a-zA-Z0-9_-]+)",
        r"[?&]id=([a-zA-Z0-9_-]+)",
        r"/uc\?.*id=([a-zA-Z0-9_-]+)",
    ):
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None

def detect_archive_type(path: Path) -> Optional[str]:
    if zipfile.is_zipfile(path):
        return "zip"
    if tarfile.is_tarfile(path):
        return "tar"
    return None


def extract_archive(archive_path: Path, destination: Path, password: str = "") -> Path:
    destination = clean_directory(destination)
    root = destination.resolve()
    def safe_target(name):
        candidate = (root / name).resolve()
        if candidate != root and root not in candidate.parents:
            raise ValueError("Arşiv güvenli olmayan dosya yolu içeriyor.")
        return candidate
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as archive:
            for entry in archive.infolist():
                safe_target(entry.filename)
                if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Arşivde sembolik bağlantı bulunuyor.")
            if sum(e.file_size for e in archive.infolist()) > shutil.disk_usage(root).free:
                raise ValueError("Arşivi açmak için yeterli boş disk alanı yok.")
            archive.extractall(root, pwd=password.encode() if password else None)
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as archive:
            entries = archive.getmembers()
            for entry in entries:
                safe_target(entry.name)
                if not (entry.isfile() or entry.isdir()):
                    raise ValueError("Arşivde özel dosya veya bağlantı bulunuyor.")
            if sum(e.size for e in entries) > shutil.disk_usage(root).free:
                raise ValueError("Arşivi açmak için yeterli boş disk alanı yok.")
            archive.extractall(root, members=entries)
    else:
        raise RuntimeError("ZIP veya TAR arşivi seçin.")
    return root

def path_has_dataset_files(path: Path) -> bool:
    return bool(image_files(path) or raw_files(path))

def select_configured_source_root(source_root: Path, config: dict) -> Path:
    source_root = Path(source_root)
    aliases = [
        normalize_folder_name(value)
        for value in config.get("source_root_aliases", [])
        if str(value).strip()
    ]
    if not aliases:
        return source_root

    candidates = []
    for directory in directory_candidates(source_root):
        normalized = normalize_folder_name(directory.name)
        if normalized not in aliases:
            continue
        file_count = len(image_files(directory)) + len(raw_files(directory))
        if file_count:
            candidates.append((len(directory.parts), -file_count, directory))

    if candidates:
        candidates.sort(key=lambda item: (item[0], item[1], str(item[2])))
        selected = candidates[0][2]
        print("Selected dataset folder from shared source:", selected)
        return selected

    if config.get("allow_source_root_fallback") and path_has_dataset_files(source_root):
        print("Using Kaggle source root as the dataset folder:", source_root)
        return source_root

    visible_directories = sorted({
        directory.name
        for directory in source_root.rglob("*")
        if directory.is_dir()
    })[:30]
    raise FileNotFoundError(
        "The shared source was downloaded, but no folder matched "
        f"{config.get('source_root_aliases', [])}. "
        f"Visible folders include: {visible_directories}"
    )

def expand_nested_archives(source_root: Path, password: str = "") -> Path:
    source_root = Path(source_root)
    archive_paths = []

    if source_root.is_file():
        if detect_archive_type(source_root):
            archive_paths = [source_root]
        else:
            return source_root.parent
    else:
        for path in source_root.rglob("*"):
            if path.is_file() and detect_archive_type(path):
                archive_paths.append(path)

    if not archive_paths:
        return source_root

    nested_root = EXTRACT_ROOT / "nested_archives"
    clean_directory(nested_root)
    for index, archive_path in enumerate(sorted(archive_paths, key=str), start=1):
        destination = nested_root / f"archive_{index:03d}_{safe_filename_stem(archive_path.stem)}"
        try:
            extract_archive(archive_path, destination, password=password)
        except Exception as error:
            raise RuntimeError(
                f"Could not extract nested archive {archive_path}: {error}"
            ) from error
    return nested_root

def prepare_shared_source_root(source_root: Path, config: dict) -> Path:
    source_root = Path(source_root)
    try:
        return select_configured_source_root(source_root, config)
    except FileNotFoundError as first_error:
        expanded = expand_nested_archives(
            source_root,
            password=str(config.get("archive_password", "") or ""),
        )
        if expanded == source_root:
            raise first_error
        return select_configured_source_root(expanded, config)

def download_dataset_source(url: str, config: Optional[dict] = None) -> Path:
    url = str(url).strip()
    if not url:
        raise ValueError(
            "No direct URL is configured. Open the official page and paste "
            "a current Drive folder/file or direct ZIP/TAR URL."
        )

    clean_directory(DOWNLOAD_ROOT)
    clean_directory(EXTRACT_ROOT)

    config = config or {}
    method = config.get("download_method", "auto")
    password = str(config.get("archive_password", "") or "")

    if method in {"manual_browser", "manual_contact", "manual_sample_only"}:
        raise RuntimeError(
            config.get("download_note")
            or "This dataset requires browser-based or author-approved access."
        )

    if method == "kaggle_dataset" or is_kaggle_dataset_url(url):
        import kagglehub
        handle = kaggle_dataset_handle(
            config.get("kaggle_dataset_ref") or url
        )
        try:
            downloaded_path = Path(kagglehub.dataset_download(handle))
        except Exception as error:
            raise RuntimeError(
                "Kaggle download failed. For a public dataset this usually "
                "works anonymously. If Kaggle requests authentication, add "
                "a Google Colab secret named KAGGLE_API_TOKEN and run again. "
                f"Original error: {error}"
            ) from error
        return prepare_shared_source_root(downloaded_path, config)

    if method == "huggingface_dataset" or is_huggingface_dataset_url(url):
        raise RuntimeError("Büyük ve erişim koşullu arşivi önce Drive ya da dosya yükleme ile hazırlayın.")
        from huggingface_hub import snapshot_download
        repo_id = huggingface_dataset_repo_id(url)
        target = DOWNLOAD_ROOT / repo_id.replace("/", "__")
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(target),
            local_dir_use_symlinks=False,
        )
        return target

    if is_google_local_folder_url(url):
        import gdown
        result = gdown.download_folder(
            url=url,
            output=str(DOWNLOAD_ROOT),
            quiet=False,
            use_cookies=False,
            remaining_ok=False,
        )
        if not result:
            raise RuntimeError("Google Drive folder download failed.")
        return DOWNLOAD_ROOT

    output = DOWNLOAD_ROOT / "dataset_download"

    if is_google_drive_url(url):
        import gdown
        file_id = extract_google_drive_file_id(url)
        if not file_id:
            raise ValueError("Google Drive file ID could not be parsed.")
        downloaded = gdown.download(
            url=f"https://drive.google.com/uc?id={file_id}",
            output=str(output),
            quiet=False,
            fuzzy=True,
        )
        if not downloaded:
            raise RuntimeError("Google Drive file download failed.")
    else:
        # OneDrive paylaşım bağlantıları onay, çerez ya da
        # elle indirilmiş arşiv gerektirebilir. wget yalnız doğrudan
        # dosya adresleri için kullanılır. Yanıt HTML ise kullanıcıdan
        # arşivi elle indirip Drive veya dosya yükleme seçeneğini kullanması istenir.
        subprocess.run(
            [
                "wget", "--content-disposition", "--trust-server-names",
                "--max-redirect=20", "-O", str(output), url,
            ],
            check=True,
        )

        try:
            with output.open("rb") as handle:
                header = handle.read(512).lower()
        except OSError:
            header = b""

        if b"<html" in header or b"<!doctype html" in header:
            raise RuntimeError(
                "This link opened a browser/share page instead of a dataset "
                "archive. Download it from the official page, then use "
                "'Validate / Install Local'."
            )

    if detect_archive_type(output):
        return extract_archive(output, EXTRACT_ROOT, password=password)

    raise RuntimeError(
        "Downloaded file is not a supported ZIP/TAR archive. "
        "Use a shared Drive folder or archive URL."
    )

def resolve_local_source(local_path: str, config: Optional[dict] = None) -> Path:
    config = config or {}
    password = str(config.get("archive_password", "") or "")
    path = Path(str(local_path).strip())
    if not path.exists():
        raise FileNotFoundError(f"Local source not found: {path}")
    if path.is_dir():
        return path
    if detect_archive_type(path):
        return extract_archive(path, EXTRACT_ROOT, password=password)
    raise RuntimeError("Local source must be a directory or ZIP/TAR archive.")

# ============================================================
# VERİ KLASÖRÜ YAPISINI BULMA
# ============================================================

LOW_NAMES = {
    "low", "lowlight", "low_light", "input", "inputs", "dark", "lq", "source",
    "short", "short_exposure",
}
NORMAL_NAMES = {
    "normal", "normal_light", "high", "highlight", "high_light", "gt",
    "groundtruth", "ground_truth", "target", "targets", "hq", "bright",
    "well_exposed", "long", "long_exposure", "reference",
}
TRAIN_NAMES = {"train", "training", "training_set", "trainset", "our485"}
TEST_NAMES = {
    "test", "testing", "testing_set", "testset", "evaluation", "eval",
    "eval15", "validation", "val",
}
VISIBLE_NAMES = {"visible", "vis", "rgb"}
INFRARED_NAMES = {"infrared", "ir", "thermal"}

def directory_candidates(root: Path):
    root = Path(root)
    return [root] + [path for path in root.rglob("*") if path.is_dir()]

def folder_name_matches(path: Path, accepted_names: set[str]) -> bool:
    normalized = normalize_folder_name(path.name)
    accepted = {normalize_folder_name(name) for name in accepted_names}
    return normalized in accepted

def find_named_directories(root: Path, accepted_names: set[str]):
    matches = []
    for path in directory_candidates(root):
        if folder_name_matches(path, accepted_names):
            count = len(image_files(path)) + len(raw_files(path))
            matches.append((count, len(path.parts), path))
    matches.sort(key=lambda item: (-item[0], item[1], str(item[2])))
    return [path for _, _, path in matches]

def find_child_data_directory(parent: Path, accepted_names: set[str]):
    parent = Path(parent)
    if parent.exists():
        direct = [
            path for path in parent.iterdir()
            if path.is_dir()
            and folder_name_matches(path, accepted_names)
            and (image_files(path) or raw_files(path))
        ]
        if direct:
            direct.sort(
                key=lambda path: len(image_files(path)) + len(raw_files(path)),
                reverse=True,
            )
            return direct[0]

    matches = [
        path for path in find_named_directories(parent, accepted_names)
        if image_files(path) or raw_files(path)
    ]
    return matches[0] if matches else None

def find_standard_paired_structure(root: Path):
    for candidate in directory_candidates(root):
        structure = {
            "train_low": candidate / "Train" / "Low",
            "train_normal": candidate / "Train" / "Normal",
            "test_low": candidate / "Test" / "Low",
            "test_normal": candidate / "Test" / "Normal",
        }
        if all(path.exists() and image_files(path) for path in structure.values()):
            return structure
    return None

def find_generic_paired_structure(root: Path):
    train_roots = find_named_directories(root, TRAIN_NAMES)
    test_roots = find_named_directories(root, TEST_NAMES)

    for train_root in train_roots:
        train_low = find_child_data_directory(train_root, LOW_NAMES)
        train_normal = find_child_data_directory(train_root, NORMAL_NAMES)
        if not train_low or not train_normal:
            continue

        for test_root in test_roots:
            test_low = find_child_data_directory(test_root, LOW_NAMES)
            test_normal = find_child_data_directory(test_root, NORMAL_NAMES)
            if test_low and test_normal:
                return {
                    "train_low": train_low,
                    "train_normal": train_normal,
                    "test_low": test_low,
                    "test_normal": test_normal,
                }
    return None

def find_lol_v1_structure(root: Path):
    train = find_named_directories(root, {"our485"})
    test = find_named_directories(root, {"eval15"})
    if not train or not test:
        return None
    structure = {
        "train_low": find_child_data_directory(train[0], LOW_NAMES),
        "train_normal": find_child_data_directory(train[0], NORMAL_NAMES),
        "test_low": find_child_data_directory(test[0], LOW_NAMES),
        "test_normal": find_child_data_directory(test[0], NORMAL_NAMES),
    }
    return structure if all(structure.values()) else None

def find_lol_v2_section(root: Path, names: set[str]):
    for section in find_named_directories(root, names):
        structure = (
            find_standard_paired_structure(section)
            or find_generic_paired_structure(section)
        )
        if structure:
            return structure
    return None

def find_unpaired_source(root: Path):
    for candidate in directory_candidates(root):
        standardized = candidate / "Test" / "Low"
        if standardized.exists() and image_files(standardized):
            return standardized

    candidates = []
    for path in directory_candidates(root):
        direct_count = len(image_files(path, recursive=False))
        if direct_count:
            candidates.append((direct_count, len(path.parts), path))
    if not candidates:
        raise FileNotFoundError("No image directory found.")
    candidates.sort(key=lambda item: (-item[0], item[1], str(item[2])))
    return candidates[0][2]

def detect_structure(root: Path, config: dict):
    mode = config["mode"]
    source_type = config["source_type"]

    if mode in {"unpaired_test", "detection_unpaired"}:
        if config.get("use_source_root_recursively"):
            return {"test_low": Path(root)}
        return {"test_low": find_unpaired_source(root)}

    if mode == "paired":
        if source_type == "lol_v1":
            structure = (
                find_standard_paired_structure(root)
                or find_lol_v1_structure(root)
                or find_generic_paired_structure(root)
            )
        elif source_type == "lol_v2_real":
            structure = (
                find_lol_v2_section(
                    root, {"Real_captured", "Real-Captured", "RealCaptured"}
                )
                or (find_standard_paired_structure(root) if normalize_folder_name(root.name) == "realcaptured" else None)
            )
        elif source_type == "lol_v2_synthetic":
            structure = (
                find_lol_v2_section(root, {"Synthetic"})
                or (find_standard_paired_structure(root) if normalize_folder_name(root.name) == "synthetic" else None)
            )
        else:
            structure = (
                find_standard_paired_structure(root)
                or find_generic_paired_structure(root)
            )

        if not structure:
            raise FileNotFoundError(
                "A complete paired Train/Test Low/Normal structure "
                "could not be detected safely."
            )
        return structure

    # Karmaşık veri setleri yalnız güvenli eşleştirme yapısı varsa standartlaştırılır.
    if mode in {"multi_exposure", "raw_paired", "multimodal_paired"}:
        paired = find_standard_paired_structure(root)
        if paired:
            return paired

        if mode == "multimodal_paired":
            visible = find_child_data_directory(root, VISIBLE_NAMES)
            infrared = find_child_data_directory(root, INFRARED_NAMES)
            if visible and infrared:
                return {"visible": visible, "infrared": infrared}

        return {"original": root}

    raise ValueError(f"Unsupported mode: {mode}")

# ============================================================
# GÖRÜNTÜLERİ EŞLEŞTİRME
# ============================================================

# Yalnız sınırdaki rol etiketleri temizlenir; orta kısımdaki kimlik korunur.
_PAIR_LABELS = (
    "low_light", "lowlight", "normal_light", "well_exposed",
    "ground_truth", "groundtruth", "reference", "target",
    "normal", "input", "bright", "dark", "high", "low", "image", "img", "gt",
)
_LABELS = "|".join(re.escape(label) for label in _PAIR_LABELS)
_PREFIX = re.compile(r"^(?:" + _LABELS + r")_+")
_SUFFIX = re.compile(r"_+(?:" + _LABELS + r")$")
_ATTACHED_NUMBER = re.compile(r"^(?:" + _LABELS + r")(\d+)$")


def normalized_stem(filename: str) -> str:
    """Örnek kimliğini koruyarak baştaki/sondaki rol etiketini kaldırır."""
    stem = re.sub(r"[\s_-]+", "_", Path(filename).stem.casefold().strip()).strip("_")
    if not stem:
        raise ValueError("Dosya adında örnek kimliği yok.")
    original = stem
    while True:
        candidate = _PREFIX.sub("", stem, count=1)
        candidate = _SUFFIX.sub("", candidate, count=1)
        candidate = _ATTACHED_NUMBER.sub(r"\1", candidate, count=1)
        candidate = candidate.strip("_")
        if not candidate:
            return original
        if candidate == stem:
            return stem
        stem = candidate

# GitHub'dan alınmış ortak modül varsa onu kullan; bağımsız çalışmada aynı güvenli kural geçerlidir.
import importlib.util
_pair_source = SOURCE_DIR / "dataset_names.py"
if _pair_source.is_file():
    _pair_spec = importlib.util.spec_from_file_location("retinex_dataset_names", _pair_source)
    _pair_module = importlib.util.module_from_spec(_pair_spec)
    _pair_spec.loader.exec_module(_pair_module)
    normalized_stem = _pair_module.normalized_stem

def build_map(folder: Path):
    mapping = {}
    duplicates = {}
    for path in image_files(folder):
        key = normalized_stem(path.name)
        if key in mapping:
            duplicates.setdefault(key, [mapping[key]]).append(path)
        else:
            mapping[key] = path
    return mapping, duplicates

def normalize_paired_split(
    low_source: Path,
    normal_source: Path,
    low_destination: Path,
    normal_destination: Path,
    split_name: str,
):
    low_map, low_duplicates = build_map(low_source)
    normal_map, normal_duplicates = build_map(normal_source)

    shared = sorted(set(low_map) & set(normal_map), key=natural_key)
    only_low = sorted(set(low_map) - set(normal_map), key=natural_key)
    only_normal = sorted(set(normal_map) - set(low_map), key=natural_key)

    if low_duplicates or normal_duplicates:
        raise RuntimeError(
            f"{split_name}: duplicate normalized stems detected. "
            "Automatic pairing is unsafe."
        )

    if not shared:
        raise RuntimeError(f"{split_name}: no filename-based pairs found.")

    if only_low or only_normal:
        raise RuntimeError(
            f"{split_name}: unmatched images detected. "
            f"Low-only={len(only_low)}, Normal-only={len(only_normal)}."
        )

    clean_directory(low_destination)
    clean_directory(normal_destination)

    used = set()
    failed = []
    examples = []
    filename_changed = False

    for key in shared:
        low_path = low_map[key]
        normal_path = normal_map[key]

        # Görüntünün özgün kodlaması korunur. Bu nedenle eşleşen kaynak uzantılarının
        # tam çıktı dosya adlarının aynı olması için eşit olması gerekir.
        low_ext = low_path.suffix.lower()
        normal_ext = normal_path.suffix.lower()
        if low_ext != normal_ext:
            raise RuntimeError(
                f"{split_name}: pair extension mismatch: "
                f"{low_path.name} vs {normal_path.name}. "
                "Original formats cannot be preserved while assigning one "
                "identical complete filename."
            )

        stem = safe_filename_stem(key)
        output_name = stem + low_ext
        counter = 2
        while output_name.lower() in used:
            output_name = f"{stem}_{counter}{low_ext}"
            counter += 1
        used.add(output_name.lower())

        if len(examples) < 5:
            examples.append(
                f"{low_path.name}|{normal_path.name}->{output_name}"
            )

        if low_path.name != output_name or normal_path.name != output_name:
            filename_changed = True

        low_output = low_destination / output_name
        normal_output = normal_destination / output_name

        try:
            copy_preserving_original(low_path, low_output)
            copy_preserving_original(normal_path, normal_output)
        except Exception as error:
            low_output.unlink(missing_ok=True)
            normal_output.unlink(missing_ok=True)
            failed.append(str(error))

    low_names = {path.name for path in image_files(low_destination)}
    normal_names = {path.name for path in image_files(normal_destination)}

    if not low_names or low_names != normal_names:
        raise RuntimeError(
            f"{split_name}: output Low/Normal filenames are not identical."
        )

    return {
        "pair_count": len(low_names),
        "same_filenames": True,
        "failed_count": len(failed),
        "unmatched_low_count": len(only_low),
        "unmatched_normal_count": len(only_normal),
        "filename_changed": filename_changed,
        "examples": "; ".join(examples),
    }

def normalize_unpaired(source: Path, destination: Path):
    files = image_files(source)
    if not files:
        raise RuntimeError("No images found in the selected source.")

    clean_directory(destination)
    used = set()
    failed = []
    examples = []
    filename_changed = False

    for index, source_path in enumerate(files, start=1):
        stem = safe_filename_stem(normalized_stem(source_path.name) or f"{index:06d}")
        extension = source_path.suffix.lower()
        output_name = stem + extension
        counter = 2
        while output_name.lower() in used:
            output_name = f"{stem}_{counter}{extension}"
            counter += 1
        used.add(output_name.lower())

        if len(examples) < 5:
            examples.append(f"{source_path.name}->{output_name}")
        if source_path.name != output_name:
            filename_changed = True

        try:
            copy_preserving_original(source_path, destination / output_name)
        except Exception as error:
            failed.append(str(error))

    count = len(image_files(destination))
    if not count:
        raise RuntimeError("No valid images were copied.")

    return {
        "image_count": count,
        "failed_count": len(failed),
        "filename_changed": filename_changed,
        "examples": "; ".join(examples),
    }

# ============================================================
# KARMAŞIK VERİ SETLERİNİ KORUMA
# ============================================================

def copy_complex_original(source_root: Path, target_root: Path) -> None:
    clean_directory(target_root)
    shutil.copytree(source_root, target_root / "Original", dirs_exist_ok=True)

def count_sequence_directories(root: Path) -> int:
    count = 0
    for directory in directory_candidates(root):
        direct_images = image_files(directory, recursive=False)
        direct_raw = raw_files(directory, recursive=False)
        if len(direct_images) + len(direct_raw) >= 2:
            count += 1
    return count

# ============================================================
# DOĞRULAMA
# ============================================================

def validate_paired(dataset_key: str, root_override: Optional[Path] = None):
    config = DATASETS[dataset_key]
    root = Path(root_override or config["local_folder"])

    folders = {
        "train_low": root / "Train" / "Low",
        "train_normal": root / "Train" / "Normal",
        "test_low": root / "Test" / "Low",
        "test_normal": root / "Test" / "Normal",
    }
    counts = {name: len(image_files(path)) for name, path in folders.items()}

    train_low_names = {p.name for p in image_files(folders["train_low"])}
    train_normal_names = {p.name for p in image_files(folders["train_normal"])}
    test_low_names = {p.name for p in image_files(folders["test_low"])}
    test_normal_names = {p.name for p in image_files(folders["test_normal"])}

    same_train = train_low_names == train_normal_names
    same_test = test_low_names == test_normal_names

    expected_ok = all([
        expected_matches(counts["train_low"], config.get("expected_train_low")),
        expected_matches(counts["train_normal"], config.get("expected_train_normal")),
        expected_matches(counts["test_low"], config.get("expected_test_low")),
        expected_matches(counts["test_normal"], config.get("expected_test_normal")),
    ])

    valid = (
        all(path.exists() for path in folders.values())
        and counts["train_low"] > 0
        and counts["test_low"] > 0
        and same_train
        and same_test
        and expected_ok
    )

    return {
        "valid": valid,
        "actual_train_low": counts["train_low"],
        "actual_train_normal": counts["train_normal"],
        "actual_test_low": counts["test_low"],
        "actual_test_normal": counts["test_normal"],
        "actual_pair_count": (
            len(train_low_names & train_normal_names)
            + len(test_low_names & test_normal_names)
        ),
        "actual_image_file_count": sum(counts.values()),
        "actual_raw_file_count": len(raw_files(root)),
        "actual_annotation_file_count": len(annotation_files(root)),
        "same_train_filenames": same_train,
        "same_test_filenames": same_test,
        "expected_ok": expected_ok,
    }

def validate_unpaired(dataset_key: str, root_override: Optional[Path] = None):
    config = DATASETS[dataset_key]
    root = Path(root_override or config["local_folder"])
    folder = root / "Test" / "Low"

    count = len(image_files(folder))
    expected_ok = expected_matches(count, config.get("expected_test_low"))
    valid = folder.exists() and count > 0 and expected_ok

    return {
        "valid": valid,
        "actual_train_low": 0,
        "actual_train_normal": 0,
        "actual_test_low": count,
        "actual_test_normal": 0,
        "actual_pair_count": 0,
        "actual_image_file_count": count,
        "actual_raw_file_count": len(raw_files(root)),
        "actual_annotation_file_count": len(annotation_files(root)),
        "same_train_filenames": "",
        "same_test_filenames": "",
        "expected_ok": expected_ok,
    }

def validate_complex(dataset_key: str, root_override: Optional[Path] = None):
    config = DATASETS[dataset_key]
    root = Path(root_override or config["local_folder"])

    # Karmaşık bir veri setinin açıkça eşleştirilmiş türevi zaten bulunabilir.
    paired = validate_paired(dataset_key, root)
    if paired["valid"]:
        paired["status_hint"] = "ready_standardized"
        return paired

    original = root / "Original"
    inventory_root = original if original.exists() else root
    image_count = len(image_files(inventory_root))
    raw_count = len(raw_files(inventory_root))
    annotation_count = len(annotation_files(inventory_root))
    sequence_count = count_sequence_directories(inventory_root)

    physical_count = image_count + raw_count
    expected_physical_ok = expected_matches(
        physical_count,
        config.get("expected_physical_file_count"),
    )

    # Büyük ve karmaşık veri setlerinin yayımlanmış sayıları pakete göre değişebilir.
    # Koruma durumu için dosyaların varlığı ve okunabilir envanter yeterlidir.
    valid_inventory = inventory_root.exists() and physical_count > 0

    return {
        "valid": valid_inventory,
        "actual_scene_count": "",
        "actual_sequence_count": sequence_count,
        "actual_train_low": 0,
        "actual_train_normal": 0,
        "actual_test_low": 0,
        "actual_test_normal": 0,
        "actual_pair_count": 0,
        "actual_image_file_count": image_count,
        "actual_raw_file_count": raw_count,
        "actual_annotation_file_count": annotation_count,
        "same_train_filenames": "",
        "same_test_filenames": "",
        "expected_ok": expected_physical_ok,
        "status_hint": "manual_preparation_required",
    }

def validate_dataset(dataset_key: str, root_override: Optional[Path] = None, verbose=True):
    mode = DATASETS[dataset_key]["mode"]

    if mode == "paired":
        result = validate_paired(dataset_key, root_override)
    elif mode in {"unpaired_test", "detection_unpaired"}:
        result = validate_unpaired(dataset_key, root_override)
    else:
        result = validate_complex(dataset_key, root_override)

    if verbose:
        config = DATASETS[dataset_key]
        print_header("DATASET VALIDATION")
        print("Dataset              :", dataset_key)
        print("Mode                 :", mode)
        print("Path                 :", root_override or config["local_folder"])
        print("Valid                :", result["valid"])
        print("Expected counts OK   :", result.get("expected_ok", ""))
        print("Train Low / Normal   :", result.get("actual_train_low", 0), "/", result.get("actual_train_normal", 0))
        print("Test Low / Normal    :", result.get("actual_test_low", 0), "/", result.get("actual_test_normal", 0))
        print("Pairs                :", result.get("actual_pair_count", 0))
        print("Image files          :", result.get("actual_image_file_count", 0))
        print("RAW files            :", result.get("actual_raw_file_count", 0))
        print("Annotation files     :", result.get("actual_annotation_file_count", 0))
        print("Sequence directories :", result.get("actual_sequence_count", ""))
        print("Status hint          :", result.get("status_hint", ""))

    return result

# ============================================================
# YEDEKLEME VE KAYIT
# ============================================================

def backup_invalid_dataset(dataset_key: str):
    target = Path(DATASETS[dataset_key]["local_folder"])
    if not target.exists():
        return None

    backup = target.parent / f"{target.name}.__{BACKUP_LABEL}_{now_stamp()}"
    counter = 2
    while backup.exists():
        backup = target.parent / f"{target.name}.__{BACKUP_LABEL}_{now_stamp()}_{counter}"
        counter += 1

    target.rename(backup)
    print("Existing invalid dataset preserved at:", backup)
    return backup

def normalize_and_save(
    dataset_key: str,
    source_root: Path,
    source_url: str = "",
    backup_path: Optional[Path] = None,
):
    config = DATASETS[dataset_key]
    mode = config["mode"]
    structure = detect_structure(source_root, config)

    local_target = NORMALIZED_ROOT / re.sub(
        r"[^a-zA-Z0-9_-]+", "_", dataset_key
    )
    clean_directory(local_target)

    filename_changed = False
    examples = []
    failed_count = 0
    unmatched_low = 0
    unmatched_normal = 0
    notes = ""

    if all(key in structure for key in (
        "train_low", "train_normal", "test_low", "test_normal"
    )):
        train_result = normalize_paired_split(
            structure["train_low"],
            structure["train_normal"],
            local_target / "Train" / "Low",
            local_target / "Train" / "Normal",
            "Train",
        )
        test_result = normalize_paired_split(
            structure["test_low"],
            structure["test_normal"],
            local_target / "Test" / "Low",
            local_target / "Test" / "Normal",
            "Test",
        )
        filename_changed = (
            train_result["filename_changed"] or test_result["filename_changed"]
        )
        examples = [train_result["examples"], test_result["examples"]]
        failed_count = train_result["failed_count"] + test_result["failed_count"]
        unmatched_low = (
            train_result["unmatched_low_count"]
            + test_result["unmatched_low_count"]
        )
        unmatched_normal = (
            train_result["unmatched_normal_count"]
            + test_result["unmatched_normal_count"]
        )
        notes = "Safely standardized as paired Train/Test Low/Normal."

    elif mode in {"unpaired_test", "detection_unpaired"}:
        result = normalize_unpaired(
            structure["test_low"],
            local_target / "Test" / "Low",
        )
        filename_changed = result["filename_changed"]
        examples = [result["examples"]]
        failed_count = result["failed_count"]

        # Varsa açıklama ve etiket dosyalarını koru.
        annotations = annotation_files(source_root)
        if annotations:
            annotation_root = local_target / "Annotations"
            for source in annotations:
                relative = source.relative_to(source_root)
                destination = annotation_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)

        notes = "Standardized as reference-free Test/Low."

    else:
        copy_complex_original(source_root, local_target)

        if mode == "multimodal_paired" and "visible" in structure:
            notes = (
                "Original visible/infrared pairs preserved. "
                "Not converted to Low/Normal automatically."
            )
        elif mode == "raw_paired":
            notes = (
                "Original RAW files preserved. RAW development and "
                "Low/Normal export require an explicit camera pipeline."
            )
        else:
            notes = (
                "Original multi-exposure structure preserved. "
                "Low/reference exposure selection requires an explicit policy."
            )

    local_validation = validate_dataset(
        dataset_key,
        root_override=local_target,
        verbose=True,
    )
    if not local_validation["valid"]:
        raise RuntimeError(
            "Prepared local dataset failed validation. Nothing was written to the Colab dataset folder."
        )

    drive_target = Path(config["local_folder"])
    temporary = drive_target.parent / f"{drive_target.name}.__uploading__"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(local_target, temporary)

    temporary_validation = validate_dataset(
        dataset_key,
        root_override=temporary,
        verbose=False,
    )
    if not temporary_validation["valid"]:
        shutil.rmtree(temporary, ignore_errors=True)
        raise RuntimeError("Temporary Colab copy failed validation.")

    if drive_target.exists():
        emergency_backup = backup_invalid_dataset(dataset_key)
        if backup_path is None:
            backup_path = emergency_backup

    try:
        temporary.rename(drive_target)
    except Exception:
        if backup_path and Path(backup_path).exists() and not drive_target.exists():
            Path(backup_path).rename(drive_target)
        raise
    final = validate_dataset(dataset_key, verbose=True)

    status = final.get("status_hint")
    if not status:
        status = "ready" if final["valid"] else "invalid"

    row = base_info_row(dataset_key)
    row.update(final)
    row.update({
        "status": status,
        "download_url": source_url or config.get("direct_download_url", ""),
        "checked_at": now_iso(),
        "installed_at": now_iso(),
        "backup_path": str(backup_path) if backup_path else "",
        "filename_changed": filename_changed,
        "original_filename_examples": " || ".join(item for item in examples if item),
        "corrupted_or_failed_count": failed_count,
        "unmatched_low_count": unmatched_low,
        "unmatched_normal_count": unmatched_normal,
        "notes": notes,
    })
    upsert_info_row(dataset_key, row)

    print_header("DATASET SAVED")
    print("Dataset :", dataset_key)
    print("Path    :", drive_target)
    print("Status  :", status)
    print("info.csv:", INFO_CSV)

# ============================================================
# İŞ AKIŞI
# ============================================================

def check_existing_state(dataset_key: str):
    target = Path(DATASETS[dataset_key]["local_folder"])
    if not target.exists():
        return "missing", None

    result = validate_dataset(dataset_key, verbose=True)

    # Karmaşık veri setleri elle hazırlama gerekse de geçerli envanter olabilir.
    # Yalnız bu nedenle arşivleme yapma.
    if result["valid"]:
        row = base_info_row(dataset_key)
        row.update(result)
        row.update({
            "status": result.get("status_hint", "ready"),
            "checked_at": now_iso(),
            "notes": "Existing dataset passed the applicable validation mode.",
        })
        upsert_info_row(dataset_key, row)
        return "valid", None

    backup = backup_invalid_dataset(dataset_key)
    row = base_info_row(dataset_key)
    row.update(result)
    row.update({
        "status": "archived_invalid",
        "checked_at": now_iso(),
        "backup_path": str(backup) if backup else "",
        "notes": "Invalid existing dataset archived with timestamp.",
    })
    upsert_info_row(dataset_key, row)
    return "invalid", backup

def install_from_url(dataset_key: str, url: str, force=False):
    # Geçerli mevcut veri yalnız açık yeniden oluşturma seçeneğinde değiştirilir.
    target = Path(DATASETS[dataset_key]["local_folder"])
    if not force and target.exists() and validate_dataset(dataset_key, verbose=True)["valid"]:
        print("Mevcut veri seti geçerli; yeniden indirme yapılmadı.")
        return
    source = download_dataset_source(url, DATASETS[dataset_key])
    normalize_and_save(dataset_key, source, url)

def install_from_local(dataset_key: str, local_path: str, force=False):
    target = Path(DATASETS[dataset_key]["local_folder"])
    if not force and target.exists() and validate_dataset(dataset_key, verbose=True)["valid"]:
        print("Mevcut veri seti geçerli; yeniden yükleme yapılmadı.")
        return
    source = resolve_local_source(local_path, DATASETS[dataset_key])
    source = prepare_shared_source_root(source, DATASETS[dataset_key])
    normalize_and_save(dataset_key, source, f"local:{local_path}")

def refresh_all_info():
    print_header("REFRESHING INFO.CSV")
    for dataset_key, config in DATASETS.items():
        target = Path(config["local_folder"])
        row = base_info_row(dataset_key)

        if not target.exists():
            row.update({
                "status": "missing",
                "checked_at": now_iso(),
                "notes": "Dataset folder does not exist.",
            })
        else:
            result = validate_dataset(dataset_key, verbose=False)
            row.update(result)
            row.update({
                "status": (
                    result.get("status_hint")
                    or ("ready" if result["valid"] else "invalid")
                ),
                "checked_at": now_iso(),
                "notes": "Inventory refreshed.",
            })

        upsert_info_row(dataset_key, row)
        print(dataset_key, "->", row["status"])

    print("Updated:", INFO_CSV)

