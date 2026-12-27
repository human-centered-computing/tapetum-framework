# @title 5.1.2. RetinexNet-3C-Refinement — Eğitim ve Test
# START — Changed by Murat Delen
# Title: Immutable GitHub Code loader
# Description: Colab only downloads and verifies source, then opens the chosen panel.
from pathlib import Path
import hashlib, urllib.request, importlib.util
_revision='6c9153a6d45467fc036aceae2bba286551eee815'
_url='https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/'+_revision+'/Retinex-Tapetum-2026/code/bootstrap.py'
_data=urllib.request.urlopen(_url,timeout=60).read()
if hashlib.sha256(_data).hexdigest()!='375aeabb3a306946518087c8e5f3226fb371e3c37800c6eee1a581265ba5598d':raise ValueError('Bootstrap SHA mismatch')
_path=Path('/content/Retinex-Tapetum-2026/code/bootstrap.py');_path.parent.mkdir(parents=True,exist_ok=True);_path.write_bytes(_data)
_spec=importlib.util.spec_from_file_location('retinex_code_bootstrap',_path);_bootstrap=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_bootstrap)
_code=_bootstrap.load(_revision,'60c9a68a5930b337fbfdbbf9f62bcb4d80302acde061d1f7b7a31632d44a1378')
_ui_spec=importlib.util.spec_from_file_location('retinex_refinement_ui',_code/'RetinexNet-3C-Refinement/colab_ui.py')
_ui=importlib.util.module_from_spec(_ui_spec);_ui_spec.loader.exec_module(_ui)
_ui.show(globals().get('DATASETS',{}))
# END — Changed by Murat Delen
