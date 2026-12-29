# @title 4.1. RetinexNet — Eğitim ve Test
from pathlib import Path
import hashlib, urllib.request, zipfile, runpy, os
os.environ["RETINEX_DRIVE_BASE"] = str(globals().get("DRIVE_BASE", "/content/drive/MyDrive/Retinex-Tapetum-2026"))
_release = Path('/content/Retinex-Tapetum-2026/_source') / 'model-panels-0f59091b5be23d1d.zip'
_release.parent.mkdir(parents=True, exist_ok=True)
_sha = '0f59091b5be23d1d7ff4af2af39201ec606aff8f2b6349aa5f531d1c32b20254'
if not _release.is_file() or hashlib.sha256(_release.read_bytes()).hexdigest() != _sha:
    _data = urllib.request.urlopen('https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/main/Retinex-Tapetum-2026/code/releases/model-panels-0f59091b5be23d1d.zip', timeout=120).read()
    assert hashlib.sha256(_data).hexdigest() == _sha, 'GitHub kaynak paketi doğrulanamadı'
    _release.write_bytes(_data)
_code = _release.parent / 'models-0f59091b5be23d1d'
with zipfile.ZipFile(_release) as _z: _z.extractall(_code)
runpy.run_path(str(_code/'RetinexNet'/'standard_panel.py'))['show'](globals().get('DATASETS', {}))
