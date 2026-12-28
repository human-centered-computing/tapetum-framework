# @title 4.1. RetinexNet — Eğitim ve Test
from pathlib import Path
import hashlib, urllib.request, zipfile, runpy, os
os.environ["RETINEX_DRIVE_BASE"] = str(globals().get("DRIVE_BASE", "/content/drive/MyDrive/Retinex-Tapetum-2026"))
_release = Path('/content/Retinex-Tapetum-2026/_source') / 'model-panels-bc7c5a9457968473.zip'
_release.parent.mkdir(parents=True, exist_ok=True)
_sha = 'bc7c5a9457968473aa97a525ff48c215c5c48d6d319b72b611364b73c1d093c4'
if not _release.is_file() or hashlib.sha256(_release.read_bytes()).hexdigest() != _sha:
    _data = urllib.request.urlopen('https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/main/Retinex-Tapetum-2026/code/releases/model-panels-bc7c5a9457968473.zip', timeout=120).read()
    assert hashlib.sha256(_data).hexdigest() == _sha, 'GitHub kaynak paketi doğrulanamadı'
    _release.write_bytes(_data)
_code = _release.parent / 'models-bc7c5a9457968473'
with zipfile.ZipFile(_release) as _z: _z.extractall(_code)
runpy.run_path(str(_code/'RetinexNet'/'standard_panel.py'))['show'](globals().get('DATASETS', {}))
