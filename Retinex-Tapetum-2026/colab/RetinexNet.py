# @title 4.1. RetinexNet — Eğitim ve Test
from pathlib import Path
import hashlib, urllib.request, zipfile, runpy
_release = Path('/content/Retinex-Tapetum-2026/_source') / 'model-panels-cb79dab7bb76eed2.zip'
_release.parent.mkdir(parents=True, exist_ok=True)
_sha = 'cb79dab7bb76eed29bf8ee8e2df6e02038fde76aa5b21fa57a13773dfefa02a0'
if not _release.is_file() or hashlib.sha256(_release.read_bytes()).hexdigest() != _sha:
    _data = urllib.request.urlopen('https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/main/Retinex-Tapetum-2026/code/releases/model-panels-cb79dab7bb76eed2.zip', timeout=120).read()
    assert hashlib.sha256(_data).hexdigest() == _sha, 'GitHub kaynak paketi doğrulanamadı'
    _release.write_bytes(_data)
_code = _release.parent / 'models-cb79dab7bb76eed2'
with zipfile.ZipFile(_release) as _z: _z.extractall(_code)
runpy.run_path(str(_code/'RetinexNet'/'standard_panel.py'))['show'](globals().get('DATASETS', {}))
