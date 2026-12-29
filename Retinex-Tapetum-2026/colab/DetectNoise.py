# @title Detect Noise — İki model karşılaştırması
REFERENCE_MODEL = "RetinexNet" # @param ["RetinexNet","RetinexNet-3C-Basic","RetinexNet-Refinement","RetinexNet-3C","Retinex-Tapetum-Basic","Retinex-Tapetum-Basic-0-1","Retinex-Tapetum-Basic-Attention","Retinex-Tapetum-Basic-Amplification","Retinex-Tapetum","Retinex-Tapetum-Basic-Sequence","Retinex-Tapetum-Sequence"]
MODEL = "RetinexNet-Refinement" # @param ["RetinexNet","RetinexNet-3C-Basic","RetinexNet-Refinement","RetinexNet-3C","Retinex-Tapetum-Basic","Retinex-Tapetum-Basic-0-1","Retinex-Tapetum-Basic-Attention","Retinex-Tapetum-Basic-Amplification","Retinex-Tapetum","Retinex-Tapetum-Basic-Sequence","Retinex-Tapetum-Sequence"]
DATASET = "LOL-v1" # @param ["LOL-v1","LOL-v2-Real_captured","LOL-v2-Synthetic","UHD-LL down4"]
from pathlib import Path
import hashlib, urllib.request, runpy
from google.colab import drive
if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")
_src = Path("/content/Retinex-Tapetum-2026/_source/detect-noise-9f1d7a3819e5")
_src.mkdir(parents=True, exist_ok=True)
_base = "https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/"
_files = [
    ("3a9819d61e022e5ccd6ace75a4dbdb9ab15d00c4/Retinex-Tapetum-2026/code/detect_noise.py", "detect_noise.py", "9f1d7a3819e5394c4d5d90e9df82de783ee38be213c1d878525a20ad261e8978"),
    ("479a0bbbfcaaeb7ad4054cfee3a6b9ae1063aaa1/Retinex-Tapetum-2026/code/RetinexNet/evaluate.py", "evaluate.py", "9b96a4c00db7519d968179529e7427c34b3f90a9d250e0ddd5920d54b628c023"),
]
for _url, _name, _sha in _files:
    _file = _src / _name
    if not _file.is_file() or hashlib.sha256(_file.read_bytes()).hexdigest() != _sha:
        _data = urllib.request.urlopen(_base + _url, timeout=120).read()
        if hashlib.sha256(_data).hexdigest() != _sha:
            raise ValueError("Detect Noise kaynak SHA doğrulanamadı: " + _name)
        _file.write_bytes(_data)
_detect = runpy.run_path(str(_src / "detect_noise.py"))
_detect["analyze"](Path(globals().get("DRIVE_BASE", "/content/drive/MyDrive/Retinex-Tapetum-2026")) / "results",
                   MODEL, DATASET, evaluate_path=_src / "evaluate.py", reference=REFERENCE_MODEL)
