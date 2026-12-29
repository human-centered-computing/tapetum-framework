# @title 4.1. RetinexNet — Eğitim ve Test
from pathlib import Path
import hashlib, urllib.request, zipfile, runpy, os
os.environ["RETINEX_DRIVE_BASE"] = str(globals().get("DRIVE_BASE", "/content/drive/MyDrive/Retinex-Tapetum-2026"))
_release = Path('/content/Retinex-Tapetum-2026/_source') / 'model-panels-705b748696357ec4.zip'
_release.parent.mkdir(parents=True, exist_ok=True)
_sha = '705b748696357ec48564c20c90885bcddfeb9ec420e7d1a91e753f0f8e6fc745'
if not _release.is_file() or hashlib.sha256(_release.read_bytes()).hexdigest() != _sha:
    _data = urllib.request.urlopen('https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/main/Retinex-Tapetum-2026/code/releases/model-panels-705b748696357ec4.zip', timeout=120).read()
    assert hashlib.sha256(_data).hexdigest() == _sha, 'GitHub kaynak paketi doğrulanamadı'
    _release.write_bytes(_data)
_code = _release.parent / 'models-705b748696357ec4'
with zipfile.ZipFile(_release) as _z: _z.extractall(_code)
runpy.run_path(str(_code/'RetinexNet'/'standard_panel.py'))['show'](globals().get('DATASETS', {}))
