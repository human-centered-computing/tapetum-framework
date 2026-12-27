# @title 5.1.2. RetinexNet-3C-Refinement — Eğitim ve Test
# START — Changed by Murat Delen
# Title: Immutable GitHub Code loader
# Description: Colab only downloads and verifies source, then opens the chosen panel.
from pathlib import Path
import hashlib, urllib.request, importlib.util
_revision='843440f36286485f744833c91591c0007fadf936'
_url='https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/'+_revision+'/Retinex-Tapetum-2026/code/bootstrap.py'
_data=urllib.request.urlopen(_url,timeout=60).read()
if hashlib.sha256(_data).hexdigest()!='42f60ce91922df496b46c20fca75566523c76fc72e7a7fb244fd897262bca1c9':raise ValueError('Bootstrap SHA mismatch')
_path=Path('/content/Retinex-Tapetum-2026/code/bootstrap.py');_path.parent.mkdir(parents=True,exist_ok=True);_path.write_bytes(_data)
_spec=importlib.util.spec_from_file_location('retinex_code_bootstrap',_path);_bootstrap=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_bootstrap)
_code=_bootstrap.load(_revision,'992daec431dd4d7953c8019a47f21ef1b8dd3ce7bb9da1d37aaeb6f102760f10')
_ui_spec=importlib.util.spec_from_file_location('retinex_refinement_ui',_code/'RetinexNet-3C-Refinement/colab_ui.py')
_ui=importlib.util.module_from_spec(_ui_spec);_ui_spec.loader.exec_module(_ui)
_ui.show(globals().get('DATASETS',{}))
# END — Changed by Murat Delen
