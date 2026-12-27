# @title 5.1.2. RetinexNet-3C-Refinement — Eğitim ve Test
# START — Changed by Murat Delen
# Title: Immutable GitHub Code loader
# Description: Colab only downloads and verifies source, then opens the chosen panel.
from pathlib import Path
import hashlib, urllib.request, importlib.util
_revision='cc1686cde137eb0ef1380192695f1562650253a5'
_url='https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/'+_revision+'/Retinex-Tapetum-2026/code/bootstrap.py'
_data=urllib.request.urlopen(_url,timeout=60).read()
if hashlib.sha256(_data).hexdigest()!='9efd328f7c343cb041e4f62b9de072a452a6c56132fb10efb89e29f4a52b4a06':raise ValueError('Bootstrap SHA mismatch')
_path=Path('/content/Retinex-Tapetum-2026/code/bootstrap.py');_path.parent.mkdir(parents=True,exist_ok=True);_path.write_bytes(_data)
_spec=importlib.util.spec_from_file_location('retinex_code_bootstrap',_path);_bootstrap=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_bootstrap)
_code=_bootstrap.load(_revision,'0962099bf580a90a7fb6fbef7b9d2fc58318478b3e8a01e7decad05ffa15209e')
_ui_spec=importlib.util.spec_from_file_location('retinex_refinement_ui',_code/'RetinexNet-3C-Refinement/colab_ui.py')
_ui=importlib.util.module_from_spec(_ui_spec);_ui_spec.loader.exec_module(_ui)
_ui.show(globals().get('DATASETS',{}))
# END — Changed by Murat Delen
