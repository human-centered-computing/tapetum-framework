# @title Comparison
REFERENCE_MODEL = "RetinexNet" # @param ["RetinexNet","RetinexNet-3C-Basic","RetinexNet-Refinement","RetinexNet-3C","Retinex-Tapetum-Basic","Retinex-Tapetum-Basic-0-1","Retinex-Tapetum-Basic-Attention","Retinex-Tapetum-Basic-Amplification","Retinex-Tapetum","Retinex-Tapetum-Basic-Sequence","Retinex-Tapetum-Sequence"]
MODEL = "RetinexNet-Refinement" # @param ["RetinexNet","RetinexNet-3C-Basic","RetinexNet-Refinement","RetinexNet-3C","Retinex-Tapetum-Basic","Retinex-Tapetum-Basic-0-1","Retinex-Tapetum-Basic-Attention","Retinex-Tapetum-Basic-Amplification","Retinex-Tapetum","Retinex-Tapetum-Basic-Sequence","Retinex-Tapetum-Sequence"]
DATASET = "LOL-v1" # @param ["LOL-v1","LOL-v2-Real_captured","LOL-v2-Synthetic","UHD-LL down4"]
MODE = "Average" # @param ["Average","All","PSNR","SSIM","LPIPS","Noise"]
from pathlib import Path
import hashlib, urllib.request, runpy
from google.colab import drive
if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")
_src = Path("/content/Retinex-Tapetum-2026/_source/comparison-8228a3cce8d5")
_src.mkdir(parents=True, exist_ok=True)
_base = "https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/"
_files = [
    ("c92fd5b302206a3cdfd745fe379c17176f546767/Retinex-Tapetum-2026/code/comparison.py", "comparison.py", "8228a3cce8d51e9e149455ef0fda7673e525f9f46de0a4630783da164d0accad"),
    ("479a0bbbfcaaeb7ad4054cfee3a6b9ae1063aaa1/Retinex-Tapetum-2026/code/RetinexNet/evaluate.py", "evaluate.py", "9b96a4c00db7519d968179529e7427c34b3f90a9d250e0ddd5920d54b628c023"),
]
for _url, _name, _sha in _files:
    _file = _src / _name
    if not _file.is_file() or hashlib.sha256(_file.read_bytes()).hexdigest() != _sha:
        _data = urllib.request.urlopen(_base + _url, timeout=120).read()
        if hashlib.sha256(_data).hexdigest() != _sha:
            raise ValueError("Comparison kaynak SHA doğrulanamadı: " + _name)
        _file.write_bytes(_data)
_comparison = runpy.run_path(str(_src / "comparison.py"))
_comparison["analyze"](Path(globals().get("DRIVE_BASE", "/content/drive/MyDrive/Retinex-Tapetum-2026")) / "results",
                   MODEL, DATASET, evaluate_path=_src / "evaluate.py", reference=REFERENCE_MODEL, mode=MODE)
