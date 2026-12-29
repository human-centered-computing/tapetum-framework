# @title 4.1. RetinexNet — Eğitim ve Test
from pathlib import Path
import hashlib, urllib.request, zipfile, runpy, os
os.environ["RETINEX_DRIVE_BASE"] = str(globals().get("DRIVE_BASE", "/content/drive/MyDrive/Retinex-Tapetum-2026"))
_release = Path('/content/Retinex-Tapetum-2026/_source') / 'model-panels-cce3465da2a2111d.zip'
_release.parent.mkdir(parents=True, exist_ok=True)
_sha = 'cce3465da2a2111d69184042204c6e44142c6972c5532f39228faa15a35f671c'
if not _release.is_file() or hashlib.sha256(_release.read_bytes()).hexdigest() != _sha:
    _data = urllib.request.urlopen('https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/main/Retinex-Tapetum-2026/code/releases/model-panels-cce3465da2a2111d.zip', timeout=120).read()
    assert hashlib.sha256(_data).hexdigest() == _sha, 'GitHub kaynak paketi doğrulanamadı'
    _release.write_bytes(_data)
_code = _release.parent / 'models-cce3465da2a2111d'
with zipfile.ZipFile(_release) as _z: _z.extractall(_code)
runpy.run_path(str(_code/'RetinexNet'/'standard_panel.py'))['show'](globals().get('DATASETS', {}))
